"""Identifier and title normalisation shared by connectors, importers and dedup."""

from __future__ import annotations

import re
import unicodedata

_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)
_ARXIV_NEW = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(v\d+)?(?![\d])")
_ARXIV_OLD = re.compile(r"\b([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?\b", re.I)


def norm_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    m = _DOI_RE.search(doi.strip())
    if not m:
        return None
    d = m.group(0).rstrip(".,;)").lower()
    # arXiv DOIs (10.48550/arxiv.XXXX) are kept but also map to arxiv ids elsewhere
    return d


def arxiv_from_doi(doi: str | None) -> str | None:
    if doi and doi.lower().startswith("10.48550/arxiv."):
        return norm_arxiv(doi.split("arxiv.", 1)[1])
    return None


def norm_arxiv(value: str | None) -> str | None:
    """Return the version-less arXiv id from an id, abs/pdf URL or DOI."""
    if not value:
        return None
    v = value.strip()
    m = _ARXIV_NEW.search(v)
    if m:
        return m.group(1)
    m = _ARXIV_OLD.search(v)
    if m:
        return m.group(1).lower()
    return None


def norm_title(title: str | None) -> str:
    if not title:
        return ""
    t = unicodedata.normalize("NFKD", title)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"<[^>]+>", " ", t)  # stray markup from APIs
    t = re.sub(r"[^a-z0-9 ]+", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def clean_text(s: str | None) -> str | None:
    if s is None:
        return None
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def guess_pub_type(venue: str | None, raw_type: str | None, arxiv_id: str | None, doi: str | None) -> str:
    rt = (raw_type or "").lower()
    v = (venue or "").lower()
    if "preprint" in rt or (arxiv_id and (not doi or doi.startswith("10.48550"))) or v in ("arxiv", "arxiv.org", "corr"):
        return "preprint"
    if any(k in rt for k in ("proceedings", "conference", "inproceedings")) or any(
        k in v for k in ("proceedings", "conference", "workshop", "symposium")
    ):
        return "conference"
    if any(k in rt for k in ("journal", "article")):
        return "journal"
    return "other"
