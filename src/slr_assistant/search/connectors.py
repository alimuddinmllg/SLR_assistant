"""Connectors for OpenAlex, Semantic Scholar and arXiv.

Each connector returns (exact_query_sent, request_url, list_of_normalised_records).
The exact query string is what PRISMA-S asks to report, so it is logged verbatim.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

from .http import PoliteClient
from .normalize import arxiv_from_doi, clean_text, guess_pub_type, norm_arxiv, norm_doi


@dataclass
class SearchResult:
    source: str
    query_sent: str
    request_url: str
    params: dict[str, Any]
    records: list[dict[str, Any]] = field(default_factory=list)


def _rec(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(source=None, source_id=None, title=None, abstract=None, authors=[], year=None, venue=None,
                doi=None, arxiv_id=None, url=None, pdf_url=None, pub_type=None, citation_count=None, raw=None)
    base.update(kw)
    base["title"] = clean_text(base["title"]) or ""
    base["abstract"] = clean_text(base["abstract"])
    base["doi"] = norm_doi(base["doi"])
    base["arxiv_id"] = norm_arxiv(base["arxiv_id"]) or arxiv_from_doi(base["doi"])
    if not base["pub_type"]:
        base["pub_type"] = guess_pub_type(base["venue"], None, base["arxiv_id"], base["doi"])
    return base


# ----------------------------------------------------------------------------- OpenAlex

OPENALEX = "https://api.openalex.org/works"
OPENALEX_PAGE = 100  # OpenAlex caps per_page at 100 (2026 API)
OPENALEX_URL_LIMIT = 7000  # GET URLs over 8,190 bytes are refused; keep a margin for filters/cursor


def _oa_auth(params: dict[str, Any]) -> dict[str, Any]:
    """Add the API key (OPENALEX_API_KEY) and polite-pool email; neither is ever logged."""
    p = dict(params)
    if key := os.environ.get("OPENALEX_API_KEY"):
        p["api_key"] = key
    if mail := os.environ.get("SLR_CONTACT_EMAIL"):
        p["mailto"] = mail
    return p


def _loggable(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k not in ("api_key", "mailto")}


def _year_filters(year_from: int | None, year_to: int | None, semantic: bool = False) -> list[str]:
    if semantic:  # search.semantic rejects publication-date filters; it accepts publication_year ranges
        if year_from and year_to:
            return [f"publication_year:{year_from}-{year_to}"]
        if year_from:
            return [f"publication_year:>{year_from - 1}"]
        if year_to:
            return [f"publication_year:<{year_to + 1}"]
        return []
    filters = []
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    return filters


def _openalex_abstract(inv: dict[str, list[int]] | None) -> str | None:
    if not inv:
        return None
    pos: list[tuple[int, str]] = [(i, w) for w, idxs in inv.items() for i in idxs]
    return " ".join(w for _, w in sorted(pos))


def openalex_work_to_record(w: dict[str, Any]) -> dict[str, Any]:
    arxiv = None
    pdf = (w.get("best_oa_location") or {}).get("pdf_url") if w.get("best_oa_location") else None
    for loc in w.get("locations") or []:
        u = (loc or {}).get("landing_page_url") or ""
        if "arxiv.org" in u:
            arxiv = norm_arxiv(u)
            pdf = pdf or (loc or {}).get("pdf_url")
    venue = (((w.get("primary_location") or {}).get("source")) or {}).get("display_name")
    doi = w.get("doi")
    return _rec(
        source="openalex", source_id=(w.get("id") or "").rsplit("/", 1)[-1], title=w.get("display_name") or w.get("title"),
        abstract=_openalex_abstract(w.get("abstract_inverted_index")),
        authors=[(a.get("author") or {}).get("display_name") for a in w.get("authorships") or [] if a.get("author")],
        year=w.get("publication_year"), venue=venue, doi=doi, arxiv_id=arxiv,
        url=(w.get("primary_location") or {}).get("landing_page_url") or w.get("id"), pdf_url=pdf,
        pub_type=guess_pub_type(venue, w.get("type"), arxiv, norm_doi(doi)),
        citation_count=w.get("cited_by_count"),
        raw={"id": w.get("id"), "type": w.get("type"), "referenced_works": w.get("referenced_works", [])},
    )


def search_openalex(client: PoliteClient, query: str, year_from: int | None = None, year_to: int | None = None,
                    max_results: int = 200) -> SearchResult:
    filters = _year_filters(year_from, year_to)
    params: dict[str, Any] = {"search": query, "per_page": min(OPENALEX_PAGE, max_results), "cursor": "*"}
    if filters:
        params["filter"] = ",".join(filters)
    out = SearchResult("openalex", query, OPENALEX + "?" + urlencode(params), dict(params))
    while len(out.records) < max_results:
        data = client.get_json(OPENALEX, _oa_auth(params))
        works = data.get("results") or []
        out.records += [openalex_work_to_record(w) for w in works]
        cursor = (data.get("meta") or {}).get("next_cursor")
        if not works or not cursor:
            break
        params["cursor"] = cursor
    out.records = out.records[:max_results]
    return out


def openalex_snowball(client: PoliteClient, openalex_id: str, direction: str, max_results: int = 200) -> SearchResult:
    """Backward = works this one cites; forward = works citing this one."""
    wid = openalex_id.rsplit("/", 1)[-1]
    if direction == "forward":
        params: dict[str, Any] = {"filter": f"cites:{wid}", "per_page": OPENALEX_PAGE, "cursor": "*"}
        res = SearchResult("openalex", f"cites:{wid}", OPENALEX + "?" + urlencode(params), dict(params))
        while len(res.records) < max_results:
            data = client.get_json(OPENALEX, _oa_auth(params))
            works = data.get("results") or []
            res.records += [openalex_work_to_record(w) for w in works]
            cursor = (data.get("meta") or {}).get("next_cursor")
            if not works or not cursor:
                break
            params["cursor"] = cursor
        res.records = res.records[:max_results]
        return res
    if direction != "backward":
        raise ValueError("direction must be 'backward' or 'forward'")
    work = client.get_json(f"{OPENALEX}/{wid}", _oa_auth({}))
    refs = [r.rsplit("/", 1)[-1] for r in work.get("referenced_works") or []][:max_results]
    res = SearchResult("openalex", f"referenced_works:{wid}", f"{OPENALEX}/{wid}", {"referenced_works_of": wid})
    for i in range(0, len(refs), 50):
        chunk = refs[i:i + 50]
        data = client.get_json(OPENALEX, _oa_auth({"filter": "openalex_id:" + "|".join(chunk), "per_page": 50}))
        res.records += [openalex_work_to_record(w) for w in data.get("results") or []]
    return res


def search_openalex_semantic(client: PoliteClient, text: str, year_from: int | None = None,
                             year_to: int | None = None, max_results: int = 50) -> SearchResult:
    """Embedding-based search (title+abstract) with a paragraph such as the research question.

    Finds papers that use none of the protocol's keywords. OpenAlex returns at most 50 per query.
    """
    text = " ".join(text.split())[:2000]
    params: dict[str, Any] = {"search.semantic": text, "per_page": min(50, max_results)}
    if filters := _year_filters(year_from, year_to, semantic=True):
        params["filter"] = ",".join(filters)
    out = SearchResult("openalex_semantic", text, OPENALEX + "?" + urlencode(params), dict(params))
    data = client.get_json(OPENALEX, _oa_auth(params))
    for w in (data.get("results") or [])[:max_results]:
        r = openalex_work_to_record(w)
        if w.get("relevance_score") is not None:
            r["raw"]["relevance_score"] = w.get("relevance_score")
        out.records.append(r)
    return out


def openalex_count(client: PoliteClient, query: str, year_from: int | None = None, year_to: int | None = None,
                   extra_filter: str | None = None) -> int:
    """Number of works matching a boolean query (one cheap request, no records)."""
    filters = _year_filters(year_from, year_to) + ([extra_filter] if extra_filter else [])
    params: dict[str, Any] = {"search": query, "per_page": 1, "select": "id"}
    if filters:
        params["filter"] = ",".join(filters)
    data = client.get_json(OPENALEX, _oa_auth(params))
    return int((data.get("meta") or {}).get("count") or 0)


def openalex_works(client: PoliteClient, *, search: str | None = None, semantic: str | None = None,
                   filter_: str | None = None, year_from: int | None = None, year_to: int | None = None,
                   max_results: int = 100,
                   select: str = "id,doi,display_name,publication_year,abstract_inverted_index,keywords,topics,"
                                 "referenced_works") -> list[dict[str, Any]]:
    """Raw works (with OpenAlex keywords/topics) for vocabulary mining. Not stored as records."""
    filters = _year_filters(year_from, year_to, semantic=bool(semantic)) + ([filter_] if filter_ else [])
    params: dict[str, Any] = {"per_page": min(OPENALEX_PAGE, max_results), "select": select}
    if search:
        params["search"] = search
        params["cursor"] = "*"
    if semantic:
        params["search.semantic"] = " ".join(semantic.split())[:2000]
        params["per_page"] = min(50, max_results)
    if filters:
        params["filter"] = ",".join(filters)
    out: list[dict[str, Any]] = []
    while len(out) < max_results:
        data = client.get_json(OPENALEX, _oa_auth(params))
        works = data.get("results") or []
        out += works
        cursor = (data.get("meta") or {}).get("next_cursor")
        if not works or not cursor or "cursor" not in params:
            break
        params["cursor"] = cursor
    return out[:max_results]


# ----------------------------------------------------------------------- Semantic Scholar

S2_BULK = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
S2_FIELDS = "title,abstract,year,venue,externalIds,authors,citationCount,openAccessPdf,publicationTypes,url"


def s2_query(blocks: list[list[str]]) -> str:
    """S2 bulk syntax: `+` = AND, `|` = OR, quotes for phrases."""
    parts = []
    for block in blocks:
        terms = [f'"{t.strip()}"' if " " in t.strip() or "-" in t.strip() else t.strip() for t in block if t.strip()]
        if terms:
            parts.append("(" + " | ".join(terms) + ")" if len(terms) > 1 else terms[0])
    return " + ".join(parts)


def s2_paper_to_record(p: dict[str, Any]) -> dict[str, Any]:
    ext = p.get("externalIds") or {}
    types = p.get("publicationTypes") or []
    return _rec(
        source="semantic_scholar", source_id=p.get("paperId"), title=p.get("title"), abstract=p.get("abstract"),
        authors=[a.get("name") for a in p.get("authors") or []], year=p.get("year"), venue=p.get("venue") or None,
        doi=ext.get("DOI"), arxiv_id=ext.get("ArXiv"), url=p.get("url"),
        pdf_url=(p.get("openAccessPdf") or {}).get("url") or None,
        pub_type=guess_pub_type(p.get("venue"), " ".join(types), ext.get("ArXiv"), norm_doi(ext.get("DOI"))),
        citation_count=p.get("citationCount"), raw={"paperId": p.get("paperId"), "externalIds": ext},
    )


def search_semantic_scholar(client: PoliteClient, query: str, year_from: int | None = None,
                            year_to: int | None = None, max_results: int = 200) -> SearchResult:
    params: dict[str, Any] = {"query": query, "fields": S2_FIELDS}
    if year_from or year_to:
        params["year"] = f"{year_from or ''}-{year_to or ''}"
    out = SearchResult("semantic_scholar", query, S2_BULK + "?" + urlencode(params), dict(params))
    while len(out.records) < max_results:
        data = client.get_json(S2_BULK, params)
        papers = data.get("data") or []
        out.records += [s2_paper_to_record(p) for p in papers]
        token = data.get("token")
        if not papers or not token:
            break
        params["token"] = token
    out.records = out.records[:max_results]
    return out


S2_RECS = "https://api.semanticscholar.org/recommendations/v1/papers/"


def s2_paper_id(doi: str | None = None, arxiv_id: str | None = None) -> str | None:
    if doi:
        return f"DOI:{doi}"
    if arxiv_id:
        return f"ARXIV:{arxiv_id}"
    return None


def search_s2_similar(client: PoliteClient, positive_ids: list[str], negative_ids: list[str] | None = None,
                      max_results: int = 100) -> SearchResult:
    """Semantic Scholar recommendations: papers similar to known-relevant seed papers.

    Ids may be S2 paper ids, `DOI:...` or `ARXIV:...`. Negative seeds push results away from
    known-irrelevant papers.
    """
    if not positive_ids:
        raise ValueError("similar-paper search needs at least one seed paper (DOI or arXiv id)")
    body = {"positivePaperIds": positive_ids[:100], "negativePaperIds": (negative_ids or [])[:100]}
    params = {"fields": S2_FIELDS, "limit": min(500, max_results)}
    data = client.post_json(S2_RECS, params, body)
    res = SearchResult("semantic_scholar_similar", "similar-to: " + ", ".join(body["positivePaperIds"]),
                       S2_RECS + "?" + urlencode(params), {**params, **body})
    res.records = [s2_paper_to_record(p) for p in (data.get("recommendedPapers") or [])][:max_results]
    return res


# ------------------------------------------------------------------------------- arXiv

ARXIV = "https://export.arxiv.org/api/query"
_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def parse_arxiv_feed(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", _NS):
        aid = e.findtext("a:id", default="", namespaces=_NS)
        if "/api/errors" in aid:
            raise RuntimeError("arXiv API error: " + (e.findtext("a:summary", default="", namespaces=_NS) or ""))
        pdf = None
        for link in e.findall("a:link", _NS):
            if link.get("title") == "pdf":
                pdf = link.get("href")
        published = e.findtext("a:published", default="", namespaces=_NS)
        doi = e.findtext("arxiv:doi", default=None, namespaces=_NS)
        jref = e.findtext("arxiv:journal_ref", default=None, namespaces=_NS)
        out.append(_rec(
            source="arxiv", source_id=norm_arxiv(aid), title=e.findtext("a:title", default="", namespaces=_NS),
            abstract=e.findtext("a:summary", default=None, namespaces=_NS),
            authors=[a.findtext("a:name", default="", namespaces=_NS) for a in e.findall("a:author", _NS)],
            year=int(published[:4]) if published[:4].isdigit() else None, venue=jref or "arXiv",
            doi=doi, arxiv_id=aid, url=aid, pdf_url=pdf,
            pub_type="preprint" if not doi else guess_pub_type(jref, None, None, norm_doi(doi)),
            raw={"published": published, "updated": e.findtext("a:updated", default=None, namespaces=_NS),
                 "journal_ref": jref},
        ))
    return out


def search_arxiv(client: PoliteClient, query: str, year_from: int | None = None, year_to: int | None = None,
                 max_results: int = 200, page_size: int = 100) -> SearchResult:
    q = query
    if year_from or year_to:
        q = f"({query}) AND submittedDate:[{year_from or 1991}01010000 TO {year_to or 2100}12312359]"
    params: dict[str, Any] = {"search_query": q, "start": 0, "max_results": min(page_size, max_results),
                              "sortBy": "relevance"}
    out = SearchResult("arxiv", q, ARXIV + "?" + urlencode(params), dict(params))
    while len(out.records) < max_results:
        r = client.get(ARXIV, params)
        batch = parse_arxiv_feed(r.text)
        out.records += batch
        if len(batch) < params["max_results"]:
            break
        params["start"] += len(batch)
    out.records = out.records[:max_results]
    return out
