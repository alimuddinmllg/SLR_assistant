"""Fetch open-access full texts for the most relevant papers, then read, extract and appraise them.

Only links the sources themselves give as open access (``pdf_url`` from OpenAlex / Semantic Scholar / arXiv,
or the arXiv identifier) are used. Each file must start with ``%PDF``; anything else is skipped and logged.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .db import Store

Progress = Callable[[str], None]


def candidates(store: Store, limit: int = 10) -> list[dict[str, Any]]:
    """Reports to fetch, most useful first: human includes, then by best relevance; never human excludes,
    never reports that already have a full text, only those with an open-access link."""
    from .screening import final_decision

    rows = store.query(
        "SELECT r.*, (SELECT max(score) FROM rank_score s WHERE s.report_id=r.id AND s.dimension='relevance') AS rel "
        "FROM report r WHERE NOT EXISTS (SELECT 1 FROM document d WHERE d.report_id=r.id) "
        "AND (r.pdf_url IS NOT NULL OR r.arxiv_id IS NOT NULL)")
    out = []
    for r in rows:
        ta, _ = final_decision(store, r["id"], "title_abstract")
        ft, _ = final_decision(store, r["id"], "full_text")
        if "exclude" in (ta, ft):
            continue
        r["_priority"] = (0 if "include" in (ta, ft) else 1, -(r.get("rel") or 0))
        out.append(r)
    out.sort(key=lambda r: r["_priority"])
    return out[:limit]


def _urls(r: dict[str, Any]) -> list[str]:
    urls = []
    if r.get("arxiv_id"):
        urls.append(f"https://arxiv.org/pdf/{r['arxiv_id']}")
    if r.get("pdf_url"):
        urls.append(r["pdf_url"])
    return list(dict.fromkeys(urls))


def fetch_and_read(store: Store, out_dir: str | Path, client: Any, limit: int = 10,
                   report_ids: list[int] | None = None, backend: Any = None, log: Progress = lambda s: None
                   ) -> dict[str, Any]:
    """Download up to ``limit`` open-access PDFs, then ingest, extract evidence, appraise and re-rank."""
    from . import appraisal as A
    from . import ranking as R
    from .extract.pipeline import extract_report
    from .ingest import ingest_pdf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = ([store.get("report", i) for i in report_ids] if report_ids else candidates(store, limit))
    got, failed = [], []
    for r in [x for x in todo if x]:
        path = out / f"report_{r['id']}.pdf"
        if not path.exists():
            for url in _urls(r):
                try:
                    data = client.get(url).content
                except Exception as e:  # noqa: BLE001 - every failure is logged and the next link tried
                    log(f"  report {r['id']}: {url} failed: {str(e)[:100]}")
                    continue
                if data[:5] == b"%PDF-":
                    path.write_bytes(data)
                    break
                log(f"  report {r['id']}: {url} is not a PDF")
        if not path.exists():
            failed.append({"report_id": r["id"], "title": r["title"], "reason": "no open-access PDF could be downloaded"})
            continue
        try:
            ingest_pdf(store, r["id"], path)
            st = extract_report(store, r["id"], backend)
            n_ev = sum(v for k, v in st.items() if k in ("table_metrics", "text_metrics", "facts", "llm_facts"))
            got.append({"report_id": r["id"], "title": r["title"], "evidence": n_ev, "pdf": str(path)})
            log(f"read report {r['id']}: {r['title'][:80]} ({n_ev} evidence entries)")
        except Exception as e:  # noqa: BLE001
            failed.append({"report_id": r["id"], "title": r["title"], "reason": str(e)[:200]})
            log(f"  report {r['id']}: could not be read: {str(e)[:120]}")
    for sid in sorted({x["study_id"] for x in store.query(
            "SELECT DISTINCT r.study_id FROM document d JOIN report r ON r.id=d.report_id")}):
        A.auto_appraise(store, sid)
    if got:
        R.rank_all(store)
    store.audit("fetch.pdfs", None, None, fetched=len(got), failed=len(failed))
    return {"read": got, "failed": failed}
