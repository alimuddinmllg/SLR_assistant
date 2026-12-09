"""Run searches / imports under the current protocol and log them for PRISMA-S."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..db import Store, now
from ..protocol import arxiv_query, boolean_query, current_protocol, require_search_allowed, split_blocks
from . import connectors as C
from .http import PoliteClient
from .importers import parse_bibtex, parse_ris


def _store_records(store: Store, run_id: int, records: list[dict[str, Any]], discovery_path: str) -> int:
    n = 0
    for r in records:
        if not r.get("title"):
            continue
        store.insert("record", search_run_id=run_id, discovery_path=discovery_path, **r)
        n += 1
    return n


def _log_run(store: Store, source: str, query: str, url: str | None, params: dict[str, Any] | None,
             version: int | None, kind: str) -> int:
    return store.insert("search_run", source=source, query_sent=query, request_url=url, params=params,
                        protocol_version=version, executed_at=now(), status="running", kind=kind)


URL_LIMITS = {"openalex": 6000, "semantic_scholar": 4000, "arxiv": 3000}


def run_database_search(store: Store, source: str, client: PoliteClient | None = None,
                        max_results: int = 200, query_override: str | None = None) -> dict[str, Any]:
    """Run the protocol query on one source. Long queries are split into logged sub-queries."""
    version = require_search_allowed(store)
    proto = current_protocol(store)
    client = client or PoliteClient()
    renders = {"openalex": boolean_query, "semantic_scholar": C.s2_query, "arxiv": arxiv_query}
    searchers = {"openalex": C.search_openalex, "semantic_scholar": C.search_semantic_scholar,
                 "arxiv": C.search_arxiv}
    if source not in renders:
        raise ValueError(f"unknown source {source!r}; use openalex, semantic_scholar, arxiv, "
                         "openalex_semantic or similar")
    render, searcher = renders[source], searchers[source]
    if query_override:
        queries = [query_override]
    else:
        queries = [render(bs) for bs in split_blocks(proto.search_terms, render, URL_LIMITS[source])]
    runs, total = [], 0
    for qi, q in enumerate(queries):
        run_id = _log_run(store, source, q, None, None, version, "database")
        try:
            res = searcher(client, q, proto.year_from, proto.year_to, max_results)
        except Exception as e:  # logged so failed sources appear in the coverage report
            store.update("search_run", run_id, status="failed", error=str(e)[:1000])
            store.audit("search.failed", "search_run", run_id, source=source, error=str(e)[:300])
            raise
        n = _store_records(store, run_id, res.records, f"search:{source}")
        params = dict(res.params)
        if len(queries) > 1:
            params["part"] = f"{qi + 1}/{len(queries)}"
        store.update("search_run", run_id, status="ok", n_results=n, query_sent=res.query_sent,
                     request_url=res.request_url, params=params)
        store.audit("search.run", "search_run", run_id, source=source, n=n)
        runs.append(run_id)
        total += n
    out: dict[str, Any] = {"run_id": runs[0], "source": source, "query": queries[0] if len(queries) == 1 else queries,
                           "n": total}
    if len(queries) > 1:
        out["parts"] = len(queries)
        out["run_ids"] = runs
    return out


def run_semantic_search(store: Store, client: PoliteClient | None = None, max_results: int = 50) -> dict[str, Any]:
    """OpenAlex embedding search, one logged run per research question (finds keyword-free matches)."""
    version = require_search_allowed(store)
    proto = current_protocol(store)
    client = client or PoliteClient()
    out = []
    for qi, rq in enumerate(proto.research_questions):
        text = f"{proto.title}. {rq}"
        run_id = _log_run(store, "openalex", text, None, None, version, "semantic")
        try:
            res = C.search_openalex_semantic(client, text, proto.year_from, proto.year_to, max_results)
        except Exception as e:
            store.update("search_run", run_id, status="failed", error=str(e)[:1000])
            raise
        n = _store_records(store, run_id, res.records, f"semantic:rq{qi + 1}")
        store.update("search_run", run_id, status="ok", n_results=n, request_url=res.request_url, params=res.params)
        store.audit("search.semantic", "search_run", run_id, rq=qi + 1, n=n)
        out.append({"run_id": run_id, "rq": qi + 1, "n": n})
    return {"source": "openalex_semantic", "runs": out, "n": sum(r["n"] for r in out)}


def run_similar(store: Store, client: PoliteClient | None = None, max_results: int = 200,
                seeds: list[str] | None = None) -> dict[str, Any]:
    """Semantic Scholar recommendations from seed papers (gold set + included reports)."""
    from ..terms.expand import seed_dois

    version = require_search_allowed(store)
    client = client or PoliteClient()
    ids = [f"DOI:{d}" for d in seed_dois(store, seeds)]
    excluded = store.query("SELECT DISTINCT r.doi FROM screening s JOIN report r ON r.id=s.report_id "
                           "WHERE s.decision='exclude' AND s.is_suggestion=0 AND r.doi IS NOT NULL LIMIT 100")
    neg = [f"DOI:{r['doi']}" for r in excluded]
    res = C.search_s2_similar(client, ids, neg, max_results)
    run_id = _log_run(store, "semantic_scholar", res.query_sent, res.request_url, res.params, version, "similar")
    n = _store_records(store, run_id, res.records, "similar:s2")
    store.update("search_run", run_id, status="ok", n_results=n)
    store.audit("search.similar", "search_run", run_id, seeds=len(ids), negatives=len(neg), n=n)
    return {"run_id": run_id, "source": "semantic_scholar_similar", "seeds": len(ids), "n": n}


def import_file(store: Store, path: str | Path, fmt: str | None = None, label: str | None = None) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    fmt = (fmt or p.suffix.lstrip(".")).lower()
    source = label or f"import:{p.name}"
    if fmt in ("ris", "txt"):
        records = parse_ris(text, source=source)
    elif fmt in ("bib", "bibtex"):
        records = parse_bibtex(text, source=source)
    else:
        raise ValueError(f"unsupported import format {fmt!r} (use .ris or .bib)")
    latest = store.one("SELECT version FROM protocol_version ORDER BY version DESC LIMIT 1")
    run_id = _log_run(store, source, f"file import: {p.name}", None, {"format": fmt},
                      latest["version"] if latest else None, "import")
    n = _store_records(store, run_id, records, f"import:{p.name}")
    store.update("search_run", run_id, status="ok", n_results=n)
    store.audit("import.file", "search_run", run_id, file=p.name, n=n)
    return {"run_id": run_id, "n": n, "format": fmt}


def run_snowball(store: Store, report_id: int, direction: str, client: PoliteClient | None = None,
                 max_results: int = 200) -> dict[str, Any]:
    """Citation chasing from an included report via OpenAlex."""
    client = client or PoliteClient()
    rec = store.one("SELECT * FROM record WHERE report_id=? AND source='openalex' LIMIT 1", (report_id,))
    rep = store.get("report", report_id)
    if rep is None:
        raise ValueError(f"no report {report_id}")
    if rec is None:
        # resolve via DOI
        if not rep.get("doi"):
            raise ValueError("snowballing needs an OpenAlex record or a DOI for the report")
        work = client.get_json(f"{C.OPENALEX}/doi:{rep['doi']}")
        oa_id = work["id"]
    else:
        oa_id = rec["source_id"]
    version = store.scalar("SELECT max(version) FROM protocol_version")
    res = C.openalex_snowball(client, oa_id, direction, max_results)
    run_id = _log_run(store, "openalex", res.query_sent, res.request_url, res.params, version, f"snowball_{direction}")
    n = _store_records(store, run_id, res.records, f"snowball:{direction}:report{report_id}")
    store.update("search_run", run_id, status="ok", n_results=n)
    store.audit("search.snowball", "search_run", run_id, direction=direction, seed_report=report_id, n=n)
    return {"run_id": run_id, "n": n, "direction": direction}
