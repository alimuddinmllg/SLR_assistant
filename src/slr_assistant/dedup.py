"""Record -> Report -> Study reconciliation.

* Record: one hit from one source/run (kept forever, for PRISMA counts).
* Report: one publication version (arXiv preprint and the published paper are two reports).
* Study: the underlying piece of research; several reports may describe it.

Identifier matches (DOI, arXiv id, or a record that carries both) merge automatically.
Title-only matches are automatic only when they are near-certain; anything ambiguous
becomes a `merge_candidate` that a human confirms, as the design requires.
"""

from __future__ import annotations

from typing import Any

from rapidfuzz import fuzz

from .db import Store
from .search.normalize import norm_title

AUTO_TITLE = 96.0  # token_sort_ratio at/above which same-author, near-year titles merge automatically
CANDIDATE_TITLE = 85.0  # at/above this an ambiguous pair goes to a human


def _first_author_key(authors: Any) -> str:
    if not authors:
        return ""
    a = authors[0] if isinstance(authors, list) else str(authors)
    a = (a or "").strip()
    if "," in a:  # "Last, First"
        last = a.split(",", 1)[0]
    else:
        last = a.split()[-1] if a.split() else ""
    return norm_title(last)


def _is_published(rec: dict[str, Any]) -> bool:
    doi = rec.get("doi") or ""
    return bool(doi) and not doi.startswith("10.48550/")


class _Index:
    def __init__(self, store: Store):
        self.store = store
        self.by_doi: dict[str, int] = {}
        self.by_arxiv_preprint: dict[str, int] = {}
        self.by_arxiv_any: dict[str, int] = {}
        self.by_title: dict[str, list[int]] = {}
        self.reports: dict[int, dict[str, Any]] = {}
        for r in store.query("SELECT * FROM report"):
            self.add(r)

    def add(self, r: dict[str, Any]) -> None:
        self.reports[r["id"]] = r
        if r.get("doi"):
            self.by_doi[r["doi"]] = r["id"]
        if r.get("arxiv_id"):
            self.by_arxiv_any.setdefault(r["arxiv_id"], r["id"])
            if r.get("pub_type") == "preprint":
                self.by_arxiv_preprint[r["arxiv_id"]] = r["id"]
        self.by_title.setdefault(norm_title(r["title"]), []).append(r["id"])


def _new_study(store: Store, title: str) -> int:
    return store.insert("study", label=title[:120])


def _create_report(store: Store, rec: dict[str, Any], study_id: int | None) -> dict[str, Any]:
    sid = study_id or _new_study(store, rec["title"])
    rid = store.insert(
        "report", study_id=sid, title=rec["title"], doi=rec.get("doi"), arxiv_id=rec.get("arxiv_id"),
        year=rec.get("year"), venue=rec.get("venue"), pub_type=rec.get("pub_type"), authors=rec.get("authors"),
        abstract=rec.get("abstract"), url=rec.get("url"), pdf_url=rec.get("pdf_url"),
        citation_count=rec.get("citation_count"),
        version_label="preprint" if rec.get("pub_type") == "preprint" else "published",
    )
    return store.get("report", rid)  # type: ignore[return-value]


def _enrich(store: Store, report: dict[str, Any], rec: dict[str, Any]) -> None:
    upd: dict[str, Any] = {}
    for k in ("abstract", "pdf_url", "venue", "year", "url", "doi", "arxiv_id"):
        if not report.get(k) and rec.get(k):
            if k == "doi" and report.get("pub_type") == "preprint" and _is_published(rec):
                continue  # never let a journal DOI turn a preprint report into the published one
            upd[k] = rec[k]
    if rec.get("citation_count") is not None and (report.get("citation_count") or 0) < rec["citation_count"]:
        upd["citation_count"] = rec["citation_count"]
    if (not report.get("authors")) and rec.get("authors"):
        upd["authors"] = rec["authors"]
    if upd:
        store.update("report", report["id"], **upd)
        report.update(upd)


def merge_studies(store: Store, keep: int, drop: int, reason: str, actor: str = "system") -> None:
    if keep == drop:
        return
    for tbl in ("report", "evidence", "appraisal"):
        store.execute(f"UPDATE {tbl} SET study_id=? WHERE study_id=?", (keep, drop))
    store.execute("DELETE FROM study WHERE id=?", (drop,))
    store.audit("study.merge", "study", keep, actor=actor, dropped=drop, reason=reason)


def dedup(store: Store) -> dict[str, int]:
    idx = _Index(store)
    stats = {"records": 0, "new_reports": 0, "attached": 0, "study_links": 0, "candidates": 0}
    pending = store.query("SELECT * FROM record WHERE report_id IS NULL ORDER BY id")
    for rec in pending:
        stats["records"] += 1
        rid: int | None = None
        link_study: int | None = None
        reason = ""
        doi, ax = rec.get("doi"), rec.get("arxiv_id")
        if doi and doi in idx.by_doi:
            rid, reason = idx.by_doi[doi], "doi"
        elif ax and not _is_published(rec) and (ax in idx.by_arxiv_preprint or ax in idx.by_arxiv_any):
            rid, reason = idx.by_arxiv_preprint.get(ax) or idx.by_arxiv_any[ax], "arxiv_id"
        elif ax and _is_published(rec) and ax in idx.by_arxiv_any:
            # published version that names its arXiv preprint: new report, same study (identifier link)
            link_study = idx.reports[idx.by_arxiv_any[ax]]["study_id"]
            reason = "published version of arXiv preprint (identifier link)"
        else:
            # exact normalised title + same first author + year within 1 => same report
            # only when neither side has a conflicting identifier
            for cand in idx.by_title.get(norm_title(rec["title"]), []):
                r = idx.reports[cand]
                same_kind = (r.get("pub_type") == "preprint") == (rec.get("pub_type") == "preprint")
                ids_conflict = (r.get("doi") and doi and r["doi"] != doi) or (
                    r.get("arxiv_id") and ax and r["arxiv_id"] != ax)
                year_ok = not (r.get("year") and rec.get("year")) or abs(r["year"] - rec["year"]) <= 1
                author_ok = _first_author_key(r.get("authors")) == _first_author_key(rec.get("authors"))
                if same_kind and not ids_conflict and year_ok and author_ok:
                    rid, reason = cand, "title+author+year"
                    break
        if rid is not None:
            store.update("record", rec["id"], report_id=rid)
            _enrich(store, idx.reports[rid], rec)
            stats["attached"] += 1
            continue
        report = _create_report(store, rec, link_study)
        idx.add(report)
        store.update("record", rec["id"], report_id=report["id"])
        stats["new_reports"] += 1
        if link_study:
            stats["study_links"] += 1
            store.audit("study.link", "report", report["id"], reason=reason)
            continue
        # fuzzy pass against other reports for preprint/published pairs and near-duplicates
        stats_delta = _fuzzy_link(store, idx, report)
        stats["study_links"] += stats_delta[0]
        stats["candidates"] += stats_delta[1]
    store.audit("dedup.run", None, None, **stats)  # type: ignore[arg-type]
    return stats


def _fuzzy_link(store: Store, idx: _Index, report: dict[str, Any]) -> tuple[int, int]:
    links = cands = 0
    t = norm_title(report["title"])
    if len(t) < 12:
        return 0, 0
    a_key = _first_author_key(report.get("authors"))
    for other_id, other in list(idx.reports.items()):
        if other_id == report["id"] or other["study_id"] == report["study_id"]:
            continue
        score = fuzz.token_sort_ratio(t, norm_title(other["title"]))
        if score < CANDIDATE_TITLE:
            continue
        year_ok = not (other.get("year") and report.get("year")) or abs(other["year"] - report["year"]) <= 2
        author_ok = bool(a_key) and a_key == _first_author_key(other.get("authors"))
        lo, hi = sorted((report["id"], other_id))
        if score >= AUTO_TITLE and year_ok and author_ok:
            keep, drop = other["study_id"], report["study_id"]
            merge_studies(store, keep, drop, f"title {score:.0f} + first author + year (auto)")
            for r in idx.reports.values():
                if r["study_id"] == drop:
                    r["study_id"] = keep
            links += 1
        else:
            exists = store.one("SELECT id FROM merge_candidate WHERE report_a=? AND report_b=?", (lo, hi))
            if not exists:
                why = f"title similarity {score:.0f}" + ("" if author_ok else ", first author differs") + (
                    "" if year_ok else ", years differ")
                store.insert("merge_candidate", report_a=lo, report_b=hi, score=score, reason=why)
                cands += 1
    return links, cands


def resolve_candidate(store: Store, candidate_id: int, accept: bool, actor: str) -> None:
    c = store.get("merge_candidate", candidate_id)
    if c is None:
        raise ValueError(f"no merge candidate {candidate_id}")
    if c["status"] != "pending":
        raise ValueError(f"candidate {candidate_id} already {c['status']}")
    if accept:
        a, b = store.get("report", c["report_a"]), store.get("report", c["report_b"])
        assert a and b
        merge_studies(store, a["study_id"], b["study_id"], f"human-confirmed merge candidate {candidate_id}", actor)
    store.update("merge_candidate", candidate_id, status="accepted" if accept else "rejected")
    store.audit("merge_candidate.resolve", "merge_candidate", candidate_id, actor=actor, accept=accept)


def reconcile(store: Store) -> dict[str, int]:
    """Counts that must reconcile in PRISMA: records -> reports -> studies."""
    return {
        "records": store.scalar("SELECT count(*) FROM record") or 0,
        "records_unassigned": store.scalar("SELECT count(*) FROM record WHERE report_id IS NULL") or 0,
        "reports": store.scalar("SELECT count(*) FROM report") or 0,
        "studies": store.scalar("SELECT count(*) FROM study") or 0,
        "duplicates_removed": (store.scalar("SELECT count(*) FROM record WHERE report_id IS NOT NULL") or 0)
        - (store.scalar("SELECT count(*) FROM report") or 0),
        "pending_merge_candidates": store.scalar("SELECT count(*) FROM merge_candidate WHERE status='pending'") or 0,
    }
