"""RIS and BibTeX importers (Zotero, Scopus, Web of Science, IEEE Xplore, ACM DL exports)."""

from __future__ import annotations

import re
from typing import Any

from .connectors import _rec
from .normalize import guess_pub_type, norm_arxiv, norm_doi

# ------------------------------------------------------------------------------- RIS

_RIS_LINE = re.compile(r"^([A-Z][A-Z0-9])  - ?(.*)$")
_RIS_TYPES = {"JOUR": "journal", "CONF": "conference", "CPAPER": "conference", "GEN": "other",
              "UNPB": "preprint", "ELEC": "other", "RPRT": "other", "THES": "other", "BOOK": "other", "CHAP": "other"}


def parse_ris(text: str, source: str = "ris") -> list[dict[str, Any]]:
    entries: list[dict[str, list[str]]] = []
    cur: dict[str, list[str]] | None = None
    last_tag = None
    for raw in text.replace("\r\n", "\n").replace("﻿", "").split("\n"):
        m = _RIS_LINE.match(raw)
        if m:
            tag, val = m.group(1), m.group(2).strip()
            if tag == "TY":
                cur = {"TY": [val]}
                last_tag = tag
                continue
            if cur is None:
                continue
            if tag == "ER":
                entries.append(cur)
                cur, last_tag = None, None
                continue
            cur.setdefault(tag, []).append(val)
            last_tag = tag
        elif cur is not None and last_tag and raw.strip():  # continuation line
            cur[last_tag][-1] += " " + raw.strip()
    if cur:  # file without final ER
        entries.append(cur)
    out = []
    for e in entries:
        def g(*tags: str, e: dict[str, list[str]] = e) -> str | None:
            for t in tags:
                if e.get(t):
                    return e[t][0]
            return None
        title = g("TI", "T1", "CT", "BT")
        if not title:
            continue
        year_s = g("PY", "Y1", "DA") or ""
        ym = re.search(r"(19|20)\d{2}", year_s)
        url = g("UR", "L2")
        doi = g("DO") or (url if url and "doi.org" in url else None)
        arxiv = norm_arxiv(url) if url and "arxiv" in url else None
        venue = g("T2", "JO", "JF", "J2", "SE")
        ty = (g("TY") or "").upper()
        out.append(_rec(
            source=source, source_id=g("ID", "AN"), title=title, abstract=g("AB", "N2"),
            authors=e.get("AU", []) + e.get("A1", []), year=int(ym.group(0)) if ym else None, venue=venue,
            doi=doi, arxiv_id=arxiv, url=url,
            pub_type=_RIS_TYPES.get(ty) or guess_pub_type(venue, ty, arxiv, norm_doi(doi)),
            raw={k: v for k, v in e.items()},
        ))
    return out


# ---------------------------------------------------------------------------- BibTeX

def _bib_entries(text: str) -> list[tuple[str, str, str]]:
    """Return (type, key, body) for each @type{key, ...} entry, brace-balanced."""
    out = []
    i = 0
    while True:
        m = re.compile(r"@(\w+)\s*([{(])", re.S).search(text, i)
        if not m:
            break
        etype = m.group(1).lower()
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        j = m.end()
        depth = 1
        k = j
        while k < len(text) and depth:
            c = text[k]
            if c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
            k += 1
        body = text[j:k - 1]
        i = k
        if etype in ("comment", "preamble", "string"):
            continue
        key, _, fields = body.partition(",")
        out.append((etype, key.strip(), fields))
    return out


def _bib_fields(body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    i, n = 0, len(body)
    name_re = re.compile(r"\s*([\w\-:]+)\s*=\s*", re.S)
    while i < n:
        m = name_re.match(body, i)
        if not m:
            i += 1
            continue
        name = m.group(1).lower()
        i = m.end()
        if i >= n:
            break
        if body[i] == "{":
            depth, j = 1, i + 1
            while j < n and depth:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                j += 1
            val = body[i + 1:j - 1]
            i = j
        elif body[i] == '"':
            j = i + 1
            depth = 0
            while j < n and not (body[j] == '"' and depth == 0 and body[j - 1] != "\\"):
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                j += 1
            val = body[i + 1:j]
            i = j + 1
        else:
            m2 = re.match(r"[^,]+", body[i:])
            val = m2.group(0).strip() if m2 else ""
            i += len(m2.group(0)) if m2 else 1
        fields[name] = re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()
        while i < n and body[i] in " \t\r\n,":
            i += 1
    return fields


_LATEX_ACCENTS = {r"\"a": "ä", r"\"o": "ö", r"\"u": "ü", r"\'e": "é", r"\'a": "á", r"\`e": "è", r"\c c": "ç", r"\&": "&"}


def _delatex(s: str) -> str:
    for k, v in _LATEX_ACCENTS.items():
        s = s.replace(k, v)
    return s.replace("\\", "")


def parse_bibtex(text: str, source: str = "bibtex") -> list[dict[str, Any]]:
    out = []
    for etype, key, body in _bib_entries(text):
        f = _bib_fields(body)
        title = _delatex(f.get("title", ""))
        if not title:
            continue
        ym = re.search(r"(19|20)\d{2}", f.get("year", "") or f.get("date", ""))
        arxiv = None
        if f.get("archiveprefix", "").lower() == "arxiv" or "arxiv" in f.get("journal", "").lower():
            arxiv = norm_arxiv(f.get("eprint") or f.get("journal") or f.get("url"))
        elif f.get("eprint"):
            arxiv = norm_arxiv(f["eprint"])
        venue = f.get("journal") or f.get("booktitle")
        type_map = {"article": "journal", "inproceedings": "conference", "conference": "conference",
                    "misc": None, "unpublished": "preprint", "techreport": "other"}
        out.append(_rec(
            source=source, source_id=key, title=title, abstract=_delatex(f["abstract"]) if f.get("abstract") else None,
            authors=[_delatex(a.strip()) for a in re.split(r"\s+and\s+", f.get("author", "")) if a.strip()],
            year=int(ym.group(0)) if ym else None, venue=_delatex(venue) if venue else None,
            doi=f.get("doi"), arxiv_id=arxiv, url=f.get("url"),
            pub_type=("preprint" if venue and "arxiv" in venue.lower() else None)
            or type_map.get(etype) or guess_pub_type(venue, etype, arxiv, norm_doi(f.get("doi"))),
            raw={"type": etype, "key": key, **f},
        ))
    return out
