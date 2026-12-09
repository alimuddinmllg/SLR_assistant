"""Bibliographic metadata from a PDF: title, DOI, year, venue, authors, abstract and type.

Three sources, in order of trust:

1. an online lookup (OpenAlex, then Crossref) by the DOI printed on the first page, or by the
   title when no DOI is printed; it is accepted only when its title agrees with the page,
2. the layout of page 1: the largest text block that is not a running header, a journal banner,
   a degree statement or a licence notice,
3. the PDF's own metadata dictionary, used only when the layout yields nothing.

Every field records where its value came from (``sources``), so a wrong value can be traced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
from rapidfuzz import fuzz

from ..search.normalize import norm_arxiv, norm_doi, norm_title

_DOI_PREFIXED = re.compile(r"(?:doi(?:\.org)?\s*[:/]\s*|DOI\s*:?\s*)(10\.\d{4,9}/[^\s\"<>]+)", re.I)
_DOI_BARE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)")
_ARXIV_STAMP = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(v\d+)?", re.I)
_YEAR = r"((?:19[5-9]|20\d)\d)"
_MONTHS = (r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|januari|februari|maret|april|mei|juni|juli"
           r"|agustus|september|oktober|november|desember|january|february|march|june|july|august|october"
           r"|december)")

# Lines that are never the title: article-type banners, degree statements, journal/issue lines,
# licence and copyright notices, correspondence, section labels.
_BOILER = re.compile(
    r"^(research|original|review|short|brief|technical|full|regular|invited|conference|journal)?\s*"
    r"(article|paper|communication|note|report|letter)s?\s*$"
    r"|^review$|doctor of philosophy|master of (science|arts|philosophy)|bachelor of|\bph\.?d\.?\b"
    r"|\bthesis\b|\bdissertation\b|submitted (in|to|for)|partial fulfil|award(ing)? (date|institution)"
    r"|\bvol(ume)?\.?\s*[\dIVX]|\bnomor\b|\bissue\s*\d|\bno\.\s*\d|\bissn\b|\bdoi\b|doi\.org|https?://|www\."
    r"|^(the\s+)?(international\s+)?journal\b|^jurnal\b|\bjournal of\b|proceedings of|\btransactions on\b"
    r"|copyright\s*(?:©|\(c\)|\d|notice|holder|by\b|and\b|law)|^copyright\b|©|c⃝|all rights reserved|^(received|accepted|revised|published|submitted|available online)\b"
    r"|contents lists|sciencedirect|elsevier|springer|\bmdpi\b|\bieee\b|\bacm\b|licen[cs]e|open access"
    r"|creative commons|correspond|e-?mail|@|^(abstract|abstrak|keywords?|kata kunci|index terms)\b"
    r"|^page\s*\d|\bpreprint\b|arxiv|under review|research portal|link to publication|download date"
    r"|citation for published version|general rights|take down policy",
    re.I,
)
_SMALL = {"a", "an", "the", "of", "for", "and", "or", "in", "on", "to", "with", "via", "by", "at", "from", "as",
          "vs", "into", "over", "under", "using"}
_NAME_PARTICLES = {"van", "de", "der", "von", "da", "di", "del", "bin", "binti", "al", "el", "la", "le", "dos"}


@dataclass
class _Line:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold: bool
    text: str


@dataclass
class PdfMetadata:
    title: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    year: int | None = None
    venue: str | None = None
    authors: list[str] = field(default_factory=list)
    abstract: str | None = None
    pub_type: str | None = None
    sources: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("title", "doi", "arxiv_id", "year", "venue", "authors", "abstract",
                                              "pub_type", "sources", "notes")}


# ------------------------------------------------------------------------------ layout


def _page_lines(page: pymupdf.Page, pno: int) -> list[_Line]:
    """Visible text lines with size/boldness; words split into separate PDF lines are re-joined."""
    from .parser import _is_hidden

    raw: list[_Line] = []
    d: dict[str, Any] = page.get_text("dict")
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip() and not _is_hidden(s, page.rect)]
            if not spans:
                continue
            text = spans[0]["text"]
            for prev, s in zip(spans, spans[1:], strict=False):  # spans can omit the space a visible gap implies
                gap = s["bbox"][0] - prev["bbox"][2]
                sep = " " if gap > s.get("size", 10) * 0.15 and not text.endswith(" ") and not s["text"].startswith(" ") else ""
                text += sep + s["text"]
            text = re.sub(r"\s+", " ", text).strip()
            size = max(s.get("size", 10) for s in spans)
            bold = all("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16) for s in spans)
            x0, y0, x1, y1 = line.get("bbox", (0, 0, 0, 0))
            raw.append(_Line(pno, x0, y0, x1, y1, round(size, 1), bool(bold), text))
    raw.sort(key=lambda ln: (round(ln.y0 / 3), ln.x0))
    merged: list[_Line] = []
    for ln in raw:  # Word exports often put every word in its own line object
        prev = merged[-1] if merged else None
        if (prev and abs(prev.y0 - ln.y0) < 3 and abs(prev.size - ln.size) < 0.6 and 0 <= ln.x0 - prev.x1 < ln.size * 1.5):
            merged[-1] = _Line(prev.page, prev.x0, min(prev.y0, ln.y0), ln.x1, max(prev.y1, ln.y1), prev.size,
                               prev.bold and ln.bold, f"{prev.text} {ln.text}")
        else:
            merged.append(ln)
    return merged


def _blocks(lines: list[_Line]) -> list[list[_Line]]:
    """Consecutive lines of the same size, vertically close, form one block."""
    out: list[list[_Line]] = []
    for ln in lines:
        cur = out[-1] if out else None
        if cur:
            last = cur[-1]
            gap = ln.y0 - last.y1
            if abs(ln.size - last.size) < 0.6 and -ln.size * 0.5 < gap < ln.size * 1.1 and ln.x0 < last.x1 and last.x0 < ln.x1:
                cur.append(ln)
                continue
        out.append([ln])
    return out


def _join(lines: list[_Line]) -> str:
    text = ""
    for ln in lines:
        t = ln.text.strip()
        if text.endswith("-") and t[:1].islower():
            text = text[:-1] + t
        else:
            text = f"{text} {t}".strip()
    return re.sub(r"\s+", " ", text)


def _smart_case(title: str) -> str:
    letters = [c for c in title if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.9:
        return title
    words = title.lower().split()
    return " ".join(w if (i and w in _SMALL) else w[:1].upper() + w[1:] for i, w in enumerate(words))


def _title_ok(text: str) -> bool:
    words = text.split()
    if not 2 <= len(words) <= 40 or len(text) > 320:
        return False
    if _BOILER.search(text):
        return False
    letters = sum(c.isalpha() for c in text)
    return letters / max(1, len(text.replace(" ", ""))) > 0.7


def _layout_title(lines: list[_Line], height: float) -> tuple[str | None, int | None]:
    body = [ln for ln in lines if height * 0.05 < ln.y0 < height * 0.9]
    usable = [ln for ln in body if not _BOILER.search(ln.text)]
    blocks = _blocks(usable)
    best: tuple[tuple[float, int, int, float], int] | None = None
    for i, b in enumerate(blocks):
        if b[0].y0 > height * 0.75:
            continue
        text = _join(b)
        if not _title_ok(text):
            continue
        key = (b[0].size, int(len(text.split()) >= 3), int(all(ln.bold for ln in b)), -b[0].y0)
        if best is None or key > best[0]:
            best = (key, i)
    if best is None:
        return None, None
    block = blocks[best[1]]
    title = _smart_case(_join(block)).strip(" .")
    # index of the block's last line in `usable`, so authors can be read just below it
    return title, usable.index(block[-1])


def _authors_after(usable: list[_Line], idx: int) -> list[str]:
    """Names in the lines right under the title (stops at affiliations, e-mails or the abstract)."""
    names: list[str] = []
    title_y = usable[idx].y1
    for ln in usable[idx + 1: idx + 6]:
        if ln.y0 - title_y > 90:
            break
        t = re.sub(r"[\d¹²³⁴⁵⁶⁷⁸⁹⁰*∗⁎†‡§¶#☯✉✝⋆★•]+", "", ln.text).strip(" ,;")
        if not t or re.search(r"univ|institut|faculty|department|school|college|lab|@|\b(road|street|jl\.)\b", t, re.I):
            break
        parts = [p.strip() for p in re.split(r",|;|\band\b|&", t) if p.strip()]
        if len(parts) == 2 and all(len(p.split()) == 1 for p in parts):  # "Melleng, Alimuddin"
            parts = [f"{parts[1]} {parts[0]}"]
        good = [p for p in parts if 1 <= len(p.split()) <= 5 and all(
            w[:1].isupper() or w.lower() in _NAME_PARTICLES for w in p.split())]
        if not good:
            break
        names += good
        title_y = ln.y1
    return names[:30]


# ------------------------------------------------------------------------------ text rules


def find_doi(texts: list[str]) -> str | None:
    """First DOI marked as such ("doi:", "doi.org/") on the first pages, else the first bare one on page 1."""
    for t in texts:
        m = _DOI_PREFIXED.search(t)
        if m:
            return norm_doi(m.group(1))
    if texts:
        m = _DOI_BARE.search(texts[0])
        if m:
            return norm_doi(m.group(1))
    return None


def find_year(text: str, margin_text: str | None = None, max_year: int | None = None) -> tuple[int | None, str | None]:
    """Publication year from page-1 text, by the most specific cue available.

    A bare dated line ("Varna, Sep 4-6, 2023") counts only in ``margin_text`` (page header/footer),
    so dates mentioned in the body are not taken for the publication year.
    """
    max_year = max_year or date.today().year + 2
    flat = re.sub(r"\s+", " ", text)
    rules = [
        ("published_date", rf"(?:published( online)?|available online|publication date|award date|date of publication)"
                           rf"\s*:?[^.]{{0,40}}?\b{_YEAR}\b"),
        ("issue_line", rf"(?:\bvol(?:ume)?\.?|\bnomor\b|\bissue\b|\bno\.)[^\n]{{0,40}}?\b{_YEAR}\b"),
        ("copyright", rf"(?:©|c⃝|\(c\)|copyright)\s*{_YEAR}\b"),
        ("accepted_date", rf"accepted\s*:?[^.;]{{0,30}}?\b{_YEAR}\b"),
        ("dated_line", rf"\b{_MONTHS}\.?\s+(?:\d{{1,2}}\s*[–-]\s*\d{{1,2}},?\s+|\d{{1,2}},?\s+)?{_YEAR}\b"),
    ]
    lines = text.splitlines()
    margin_lines = (margin_text if margin_text is not None else text).splitlines()
    for name, pat in rules:
        rx = re.compile(pat, re.I)
        hay = [flat] if name in ("published_date", "copyright", "accepted_date") else (
            margin_lines if name == "dated_line" else lines)
        for h in hay:
            for m in rx.finditer(h):
                y = int(m.groups()[-1])
                if 1950 <= y <= max_year:
                    return y, name
    return None, None


def find_venue(lines: list[str], page_text: str | None = None) -> tuple[str | None, str | None]:
    """Venue name and publication type from banner/footer lines of page 1 (``page_text``: its reading-order text)."""
    flat = "\n".join(lines)
    if re.search(r"doctor of philosophy|doctoral (thesis|dissertation)|ph\.?d\.? (thesis|dissertation)", flat, re.I):
        inst = re.search(r"awarding institution\s*:?\s*\n?\s*([^\n]+)", flat, re.I)
        uni = inst.group(1).strip() if inst else next((ln.strip() for ln in lines if re.search(
            r"universit|institute of technology", ln, re.I) and len(ln) < 120), None)
        return (f"PhD thesis, {uni}" if uni else "PhD thesis"), "thesis"
    if re.search(r"master'?s? (thesis|dissertation)|master of (science|arts|philosophy)", flat, re.I):
        return "Master's thesis", "thesis"
    for i, ln in enumerate(lines):
        s = ln.strip()
        m = re.search(r"(Proceedings of (?:the )?[^,\n]+?)(?:,\s*pages?\b|,\s*pp\.|,\s*vol|\s*\(|,|$)", s)
        if m:
            return m.group(1).strip(), "conference"
        if re.match(r"contents lists available at", s, re.I) and i + 1 < len(lines):
            nxt = next((x.strip() for x in lines[i + 1: i + 4] if x.strip() and not re.search(
                r"sciencedirect|homepage|www\.", x, re.I)), None)
            if nxt:
                return nxt, "journal"
        m = re.match(r"((?:the\s+)?(?:international\s+)?(?:journal|jurnal)\b[^,\n]*?|(?:IEEE|ACM)\s+Transactions on [^,\n]+?)"
                     r"(?:,?\s*(?:vol(?:ume)?\.?|no\.|nomor|issue)\b.*)?$", s, re.I)
        if m and len(m.group(1)) > 8:
            return m.group(1).strip(" ,"), "journal"
    # "Citation: Author A, Author B (2023) Title. PLoS ONE 18(1): e0271081." (PLOS, Frontiers, ...)
    cite = re.search(r"\bcitation\s*:(.{0,600})", re.sub(r"\s+", " ", page_text or flat), re.I)
    if cite:
        m = re.search(r"\.\s+((?:[A-Z][\w&'-]*\.?\s+){0,7}?[A-Z][\w&'-]*\.?)\s+\d{1,4}\s*(?:\(\d+\))?\s*:", cite.group(1))
        if m:
            return m.group(1).strip(), "journal"
    m = _ARXIV_STAMP.search(flat)
    if m:
        return "arXiv", "preprint"
    return None, None


def find_abstract(pages: list[str]) -> str | None:
    """Abstract text from the first pages: from an Abstract heading up to keywords or the introduction."""
    text = "\n".join(pages)
    m = re.search(r"(?:^|\n)\s*(?:abstract|abstrak|summary)\s*[:.—–-]?\s*(?:\n|(?=[A-Z]))", text, re.I)
    if not m:
        return None
    rest = text[m.end():]
    stop = re.search(r"\n\s*(?:keywords?|key words|kata kunci|index terms|(?:1|I)\.?\s+introduction|introduction\b|"
                     r"acknowledg|table of contents|contents\n)", rest, re.I)
    chunk = rest[: stop.start() if stop else 3000]
    chunk = re.sub(r"-\n(?=[a-z])", "", chunk)
    chunk = re.sub(r"\s+", " ", chunk).strip()
    return chunk[:3000] if len(chunk.split()) >= 20 else None


# ------------------------------------------------------------------------------ main entry


def _plausible_meta_title(t: str | None) -> bool:
    if not t:
        return False
    t = t.strip()
    if re.search(r"microsoft word|\.docx?$|\.pdf$|untitled|^document\d*$", t, re.I):
        return False
    return len(t.split()) >= 3 and not _BOILER.search(t)


def extract_metadata(path: str | Path, max_pages: int = 8) -> PdfMetadata:
    """Offline metadata from the PDF's layout and text (no network)."""
    md = PdfMetadata()
    with pymupdf.open(str(path)) as doc:
        info = doc.metadata or {}
        n = min(len(doc), max_pages)
        page_texts = [doc[i].get_text("text") for i in range(n)]
        if not n:
            return md
        p1 = doc[0]
        lines = _page_lines(p1, 1)
        height = p1.rect.height
    title, idx = _layout_title(lines, height)
    if title:
        md.title, md.sources["title"] = title, "layout"
        usable = [ln for ln in lines if height * 0.05 < ln.y0 < height * 0.9 and not _BOILER.search(ln.text)]
        if idx is not None:
            md.authors = _authors_after(usable, idx)
            if md.authors:
                md.sources["authors"] = "layout"
    meta_title = (info.get("title") or "").strip()
    if not md.title and _plausible_meta_title(meta_title):
        md.title, md.sources["title"] = meta_title, "pdf_metadata"
    if not md.authors and info.get("author") and re.search(r"[;,]| and ", info["author"]):
        md.authors = [a.strip() for a in re.split(r";|,| and ", info["author"]) if len(a.strip().split()) >= 2]
        if md.authors:
            md.sources["authors"] = "pdf_metadata"

    first_pages = page_texts[:2] + [" ".join(str(info.get(k) or "") for k in ("subject", "keywords"))]
    md.doi = find_doi(first_pages)
    if md.doi:
        md.sources["doi"] = "page_text"
    m = _ARXIV_STAMP.search(page_texts[0])
    if m:
        md.arxiv_id = norm_arxiv(m.group(1))
        md.sources["arxiv_id"] = "page_text"

    line_texts = [ln.text for ln in lines]
    md.venue, md.pub_type = find_venue(line_texts, page_texts[0])
    if md.venue:
        md.sources["venue"] = "page_text"
    elif (subj := (info.get("subject") or "").strip()) and len(subj) <= 60 and re.search(r"\b(19|20)\d{2}\b", subj):
        md.venue, md.sources["venue"] = subj, "pdf_metadata"  # e.g. "RANLP 2023"

    margin = "\n".join(ln.text for ln in lines if ln.y0 < height * 0.2 or ln.y0 > height * 0.8)
    year, how = find_year("\n".join(line_texts), margin)
    if year and not (md.arxiv_id and how in ("dated_line", "accepted_date")):
        md.year, md.sources["year"] = year, f"page_text:{how}"
    elif md.arxiv_id and re.match(r"\d{4}\.", md.arxiv_id):
        md.year, md.sources["year"] = 2000 + int(md.arxiv_id[:2]), "arxiv_id"
    elif re.search(r"tex", f"{info.get('creator', '')} {info.get('producer', '')}", re.I) and (
            cd := re.match(r"D:(\d{4})", info.get("creationDate") or "")):
        md.year, md.sources["year"] = int(cd.group(1)), "pdf_metadata:creation_date"

    md.abstract = find_abstract(page_texts)
    if md.abstract:
        md.sources["abstract"] = "page_text"
    return md


# ------------------------------------------------------------------------------ online lookup


def _crossref_work(client: Any, doi: str) -> dict[str, Any] | None:
    try:
        msg = client.get_json(f"https://api.crossref.org/works/{doi}").get("message") or {}
    except Exception:
        return None
    issued = ((msg.get("issued") or msg.get("published") or {}).get("date-parts") or [[None]])[0]
    ctype = msg.get("type") or ""
    return {
        "title": (msg.get("title") or [None])[0],
        "year": issued[0] if issued else None,
        "venue": (msg.get("container-title") or [None])[0],
        "authors": [" ".join(x for x in (a.get("given"), a.get("family")) if x) for a in msg.get("author") or []],
        "abstract": re.sub(r"<[^>]+>", " ", msg["abstract"]).strip() if msg.get("abstract") else None,
        "doi": norm_doi(msg.get("DOI")),
        "pub_type": "conference" if "proceedings" in ctype else ("journal" if "journal" in ctype else
                                                                  ("thesis" if "dissertation" in ctype else None)),
        "source": "crossref",
    }


def _openalex_by_doi(client: Any, doi: str) -> dict[str, Any] | None:
    from ..search.connectors import _oa_auth, openalex_work_to_record

    try:
        w = client.get_json(f"https://api.openalex.org/works/doi:{doi}", _oa_auth({}))
    except Exception:
        return None
    r = openalex_work_to_record(w)
    return {**r, "pub_type": r.get("pub_type") if r.get("pub_type") != "other" else None, "source": "openalex"}


def _openalex_by_title(client: Any, title: str) -> dict[str, Any] | None:
    from ..search.connectors import OPENALEX, _oa_auth, openalex_work_to_record

    try:
        data = client.get_json(OPENALEX, _oa_auth({"search": title, "per_page": 5}))
    except Exception:
        return None
    want = norm_title(title)
    for w in data.get("results") or []:
        r = openalex_work_to_record(w)
        if fuzz.ratio(want, norm_title(r["title"])) >= 92:
            return {**r, "pub_type": r.get("pub_type") if r.get("pub_type") != "other" else None, "source": "openalex"}
    return None


def titles_agree(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return True
    na, nb = norm_title(a), norm_title(b)
    return fuzz.token_set_ratio(na, nb) >= 80 or fuzz.partial_ratio(na, nb) >= 90


def enrich_online(md: PdfMetadata, client: Any) -> PdfMetadata:
    """Fill or correct fields from OpenAlex/Crossref. A record whose title disagrees with the page is ignored."""
    found = None
    if md.doi:
        found = _openalex_by_doi(client, md.doi) or _crossref_work(client, md.doi)
    elif md.title:
        found = _openalex_by_title(client, md.title)
    if not found:
        return md
    src = found["source"]
    if not titles_agree(md.title, found.get("title")):
        md.notes.append(f"{src} record for {md.doi or 'the title'} has a different title "
                        f"({(found.get('title') or '')[:120]!r}); kept the values read from the PDF")
        return md
    # The page is the primary source: online values fill gaps. Index years are often the year a
    # repository deposited the item, so they replace only a weak page cue (a dated footer line,
    # an acceptance date or the file's creation date), never an issue line or a published date.
    for key in ("title", "venue", "doi", "abstract", "pub_type"):
        val = found.get(key)
        if val and not getattr(md, key):
            setattr(md, key, _smart_case(val) if key == "title" else val)
            md.sources[key] = src
    if found.get("year"):
        how = md.sources.get("year", "")
        strong = any(k in how for k in ("published_date", "issue_line", "copyright"))
        if md.year and md.year != found["year"]:
            md.notes.append(f"year: page says {md.year} ({how}), {src} says {found['year']}; "
                            f"used {'page' if strong else src}")
        if not md.year or not strong:
            md.year, md.sources["year"] = found["year"], src
    if found.get("authors") and not md.authors:
        md.authors, md.sources["authors"] = [a for a in found["authors"] if a], src
    if found.get("arxiv_id") and not md.arxiv_id:
        md.arxiv_id, md.sources["arxiv_id"] = found["arxiv_id"], src
    return md


def pdf_metadata(path: str | Path, client: Any | None = None) -> PdfMetadata:
    """Offline extraction, then online enrichment when a client is given."""
    md = extract_metadata(path)
    if client is not None:
        md = enrich_online(md, client)
    return md
