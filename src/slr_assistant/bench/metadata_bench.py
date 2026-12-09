"""Accuracy of page-1 metadata reading on public PDFs with known metadata.

Three sets, chosen to cover the layouts a review meets:

* ``arxiv``  preprints (arXiv API: title, authors, first-version year),
* ``acl``    conference proceedings (ACL Anthology BibTeX: title, authors, year, venue, DOI),
* ``plos``   journal articles (PLOS ONE via Crossref: title, authors, year, venue, DOI).

PDFs are cached in ``cache_dir`` and never redistributed. Each field is scored against the
reference; ``offline`` scores what the page alone gives, ``lookup`` adds the OpenAlex/Crossref
check that `slr add-pdf` runs by default.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from rapidfuzz import fuzz

from ..pdf.metadata import enrich_online, extract_metadata
from ..search.http import PoliteClient
from ..search.normalize import norm_doi, norm_title

Progress = Callable[[str], None]
FIELDS = ("title", "first_author", "year", "doi", "venue")


# ------------------------------------------------------------------------------ reference sets


def arxiv_set(client: PoliteClient, n: int, category: str = "cs.CL", month: str = "202401") -> list[dict[str, Any]]:
    q = f"cat:{category} AND submittedDate:[{month}010000 TO {month}282359]"
    xml = client.get("https://export.arxiv.org/api/query",
                     {"search_query": q, "start": 0, "max_results": n, "sortBy": "submittedDate",
                      "sortOrder": "ascending"}).text
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(xml).findall("a:entry", ns):
        aid = (e.findtext("a:id", "", ns) or "").rsplit("/abs/", 1)[-1]
        out.append({
            "set": "arxiv", "key": aid, "pdf_url": f"https://arxiv.org/pdf/{aid}",
            "title": re.sub(r"\s+", " ", e.findtext("a:title", "", ns)).strip(),
            "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
            "year": int((e.findtext("a:published", "", ns) or "0")[:4]), "doi": None, "venue": None,
        })
    return out


def _bib_field(bib: str, name: str) -> str | None:
    m = re.search(rf"\b{name}\s*=\s*[\"{{](.+?)[\"}}],?\s*\n\s*\w+\s*=|\b{name}\s*=\s*[\"{{](.+?)[\"}}]\s*\n}}", bib, re.S)
    if not m:
        return None
    return re.sub(r"\s+", " ", (m.group(1) or m.group(2)).replace("{", "").replace("}", "")).strip()


def acl_set(client: PoliteClient, n: int, volumes: tuple[str, ...] = ("2023.ranlp-1", "2022.acl-long")) -> list[dict[str, Any]]:
    out = []
    per = max(1, n // len(volumes))
    for vol in volumes:
        for i in range(1, per + 1):
            key = f"{vol}.{i * 3}"  # spread over the volume
            try:
                bib = client.get(f"https://aclanthology.org/{key}.bib").text
            except Exception:
                continue
            authors = [a.strip() for a in re.split(r"\s+and\s+", _bib_field(bib, "author") or "") if a.strip()]
            out.append({
                "set": "acl", "key": key, "pdf_url": f"https://aclanthology.org/{key}.pdf",
                "title": _bib_field(bib, "title"), "authors": [_flip(a) for a in authors],
                "year": int(_bib_field(bib, "year") or 0) or None, "doi": norm_doi(_bib_field(bib, "doi")),
                "venue": _bib_field(bib, "booktitle"),
            })
    return out


def plos_set(client: PoliteClient, n: int, start: str = "2023-01-01", end: str = "2023-01-31") -> list[dict[str, Any]]:
    data = client.get_json("https://api.crossref.org/journals/1932-6203/works",
                           {"filter": f"from-pub-date:{start},until-pub-date:{end},type:journal-article",
                            "rows": n, "sort": "published", "order": "asc", "select": "DOI,title,author,issued"})
    out = []
    for w in data["message"]["items"]:
        doi = norm_doi(w["DOI"])
        out.append({
            "set": "plos", "key": doi, "pdf_url": f"https://journals.plos.org/plosone/article/file?id={doi}&type=printable",
            "title": (w.get("title") or [""])[0], "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip()
                                                             for a in w.get("author") or []],
            "year": ((w.get("issued") or {}).get("date-parts") or [[None]])[0][0], "doi": doi, "venue": "PLOS ONE",
        })
    return out


def _flip(name: str) -> str:
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
        return f"{first} {last}".strip()
    return name


# ------------------------------------------------------------------------------ scoring


def _surname(name: str | None) -> str:
    if not name:
        return ""
    parts = norm_title(name).split()
    return parts[-1] if parts else ""


def score(ref: dict[str, Any], got: dict[str, Any]) -> dict[str, bool | None]:
    """Per-field correctness; None where the reference has no value for that field."""
    t_ref, t_got = norm_title(ref.get("title")), norm_title(got.get("title"))
    first_ref = ref["authors"][0] if ref.get("authors") else None
    first_got = got["authors"][0] if got.get("authors") else None
    return {
        "title": fuzz.ratio(t_ref, t_got) >= 95 if t_ref else None,
        "first_author": (_surname(first_ref) == _surname(first_got) or
                         _surname(first_ref) in norm_title(first_got or "").split()) if first_ref else None,
        "year": got.get("year") == ref.get("year") if ref.get("year") else None,
        "doi": norm_doi(got.get("doi")) == ref["doi"] if ref.get("doi") else None,
        "venue": (fuzz.token_set_ratio(norm_title(ref["venue"]), norm_title(got.get("venue") or "")) >= 80)
        if ref.get("venue") else None,
    }


def summarise(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in sorted({r["set"] for r in rows}) + ["all"]:
        sel = [r for r in rows if (s == "all" or r["set"] == s) and mode in r]
        fields = {}
        for f in FIELDS:
            vals = [r[mode][f] for r in sel if r[mode][f] is not None]
            fields[f] = {"correct": sum(vals), "n": len(vals), "accuracy": round(sum(vals) / len(vals), 3) if vals else None}
        out[s] = {"papers": len(sel), "fields": fields}
    return out


# ------------------------------------------------------------------------------ runner


def run(cache_dir: str | Path, n_per_set: int = 20, sets: tuple[str, ...] = ("arxiv", "acl", "plos"),
        lookup: bool = True, client: PoliteClient | None = None, log: Progress = lambda s: None) -> dict[str, Any]:
    cache = Path(cache_dir) / "metadata"
    cache.mkdir(parents=True, exist_ok=True)
    client = client or PoliteClient(min_interval={"aclanthology.org": 0.5, "journals.plos.org": 0.5, "arxiv.org": 3.0})
    ref_file = cache / f"reference_{'_'.join(sets)}_{n_per_set}.json"
    if ref_file.exists():
        refs = json.loads(ref_file.read_text(encoding="utf-8"))
    else:
        makers: dict[str, Callable[[Any, int], list[dict[str, Any]]]] = {"arxiv": arxiv_set, "acl": acl_set, "plos": plos_set}
        refs = []
        for s in sets:
            log(f"reference metadata: {s}")
            refs += makers[s](client, n_per_set)
        ref_file.write_text(json.dumps(refs, indent=1, ensure_ascii=False), encoding="utf-8")
    rows = []
    for ref in refs:
        pdf = cache / (re.sub(r"[^\w.-]+", "_", f"{ref['set']}_{ref['key']}") + ".pdf")
        if not pdf.exists():
            try:
                data = client.get(ref["pdf_url"]).content
                if not data.startswith(b"%PDF"):
                    raise ValueError("not a PDF")
                pdf.write_bytes(data)
            except Exception as e:
                log(f"skip {ref['key']}: {str(e)[:80]}")
                continue
        t0 = time.perf_counter()
        try:
            md = extract_metadata(pdf)
        except Exception as e:
            log(f"unreadable {ref['key']}: {str(e)[:80]}")
            continue
        row: dict[str, Any] = {"set": ref["set"], "key": ref["key"], "seconds": round(time.perf_counter() - t0, 3)}
        row["offline"] = score(ref, md.as_dict())
        row["got_offline"] = {k: md.as_dict()[k] for k in ("title", "year", "doi", "venue")} | {
            "first_author": md.authors[0] if md.authors else None}
        if lookup:
            try:
                md2 = enrich_online(md, client)
                row["lookup"] = score(ref, md2.as_dict())
            except Exception as e:
                log(f"lookup failed {ref['key']}: {str(e)[:80]}")
        row["reference"] = {k: ref.get(k) for k in ("title", "year", "doi", "venue")} | {
            "first_author": (ref.get("authors") or [None])[0]}
        rows.append(row)
        bad = [f for f, v in row["offline"].items() if v is False]
        log(f"{ref['set']:5s} {ref['key'][:28]:28s} " + ("ok" if not bad else "wrong: " + ", ".join(bad)))
    result = {"n_papers": len(rows), "offline": summarise(rows, "offline"), "rows": rows}
    if lookup:
        result["lookup"] = summarise(rows, "lookup")
    return result
