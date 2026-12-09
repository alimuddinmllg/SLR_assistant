"""Test each candidate term against the live index before it enters the protocol.

For a candidate c proposed for block b, one OpenAlex request answers three questions:
  * new hits  - records found by (c AND other blocks) NOT (current terms of b): what c adds;
  * topicality - how close a sample of those new records is to the review (TF-IDF cosine to a
    reference built from seed papers, research questions and the base query's top hits),
    relative to the base query's own sample;
  * explosion - whether c adds so many records that screening load would balloon.
Known-paper (gold set) recall is measured for the query before and after expansion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..protocol import _quote, boolean_query
from ..search.connectors import OPENALEX, _oa_auth, _openalex_abstract, _year_filters
from ..search.http import PoliteClient
from ..text import cosine, tfidf_vectors, tokens


def _or(terms: list[str]) -> str:
    q = [_quote(t) for t in terms if t.strip()]
    return q[0] if len(q) == 1 else "(" + " OR ".join(q) + ")"


def new_hits_query(blocks: list[list[str]], bi: int, term: str) -> str:
    others = [b for j, b in enumerate(blocks) if j != bi and b]
    pos = " AND ".join([_or([term]), *[_or(b) for b in others]])
    return f"({pos}) NOT {_or(blocks[bi])}" if blocks[bi] else pos


def probe(client: PoliteClient, query: str, year_from: int | None, year_to: int | None, n: int = 25,
          extra_filter: str | None = None) -> tuple[int, list[dict[str, Any]]]:
    filters = _year_filters(year_from, year_to) + ([extra_filter] if extra_filter else [])
    params: dict[str, Any] = {"search": query, "per_page": n,
                              "select": "id,doi,display_name,abstract_inverted_index"}
    if filters:
        params["filter"] = ",".join(filters)
    data = client.get_json(OPENALEX, _oa_auth(params))
    return int((data.get("meta") or {}).get("count") or 0), list(data.get("results") or [])


def _text(w: dict[str, Any]) -> str:
    return f"{w.get('display_name') or ''}. {_openalex_abstract(w.get('abstract_inverted_index')) or ''}"


@dataclass
class Topicality:
    """Reference profile of the review topic; scores samples of records against it."""

    reference_texts: list[str]
    background: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._ref_tokens = [t for txt in self.reference_texts for t in tokens(txt)]

    def mean_similarity(self, texts: list[str]) -> float:
        if not texts or not self._ref_tokens:
            return 0.0
        docs = [self._ref_tokens] + [tokens(t) for t in texts] + [tokens(t) for t in self.background]
        vecs = tfidf_vectors(docs)
        ref = vecs[0]
        sims = [cosine(ref, v) for v in vecs[1:1 + len(texts)]]
        return sum(sims) / len(sims)


@dataclass
class Policy:
    """Acceptance thresholds. `on_topic` is new-hit similarity relative to the base query's sample."""

    min_on_topic_close: float = 0.6  # synonyms, narrower terms, acronyms
    min_on_topic_loose: float = 0.75  # related, mined and model-proposed terms
    max_added_ratio_close: float = 3.0  # new hits allowed, as a multiple of the base count
    max_added_ratio_loose: float = 1.0
    min_added_floor: int = 200  # small reviews may always add this many records

    def decide(self, relation: str, checks: dict[str, Any] | None) -> tuple[str, str]:
        """Return (status, reason)."""
        same = relation in ("spelling", "compound", "acronym_expansion")
        close = relation in ("synonym", "narrower", "acronym", "variant")
        if checks is None or checks.get("error"):
            why = "not validated (offline)" if checks is None else f"validation failed: {checks['error']}"
            if same or relation == "synonym":
                return "accepted", f"{relation}: same concept, accepted without validation ({why})"
            return "proposed", f"needs review: {relation} term, {why}"
        new, base, on = checks["new_hits"], max(checks["base_count"], 1), checks.get("on_topic")
        if new == 0:
            return "rejected", "adds no records the current query does not already find"
        if same:
            return "accepted", f"{relation} variant: +{new} records"
        if relation == "broader":
            return "rejected", f"broader concept: +{new} records, too general to search on its own"
        ratio_cap = self.max_added_ratio_close if close else self.max_added_ratio_loose
        cap = max(int(ratio_cap * base), self.min_added_floor)
        min_on = self.min_on_topic_close if close else self.min_on_topic_loose
        if new > cap:
            return "rejected", f"too broad: +{new} records (limit {cap} for a {relation} term)"
        if on is not None and on < min_on:
            return "rejected", f"off-topic: sample of new records scores {on:.2f} of the base query (need {min_on:.2f})"
        return "accepted", f"+{new} records, topicality {on:.2f} of base" if on is not None else f"+{new} records"


def check_candidate(client: PoliteClient, blocks: list[list[str]], bi: int, term: str,
                    year_from: int | None, year_to: int | None, base_count: int, base_sim: float,
                    topic: Topicality, sample: int = 25) -> dict[str, Any]:
    q = new_hits_query(blocks, bi, term)
    try:
        count, works = probe(client, q, year_from, year_to, n=sample)
    except Exception as e:  # one failing probe must not stop the run
        return {"query": q, "error": str(e)[:200]}
    texts = [_text(w) for w in works]
    sim = topic.mean_similarity(texts) if texts else None
    on = None if sim is None or base_sim <= 0 else round(min(sim / base_sim, 1.5), 3)
    return {"query": q, "new_hits": count, "base_count": base_count, "on_topic": on,
            "sample_titles": [w.get("display_name") for w in works[:5]]}


def gold_recall_live(client: PoliteClient, blocks: list[list[str]], gold_dois: list[str],
                     year_from: int | None, year_to: int | None) -> dict[str, Any]:
    """How many known-relevant papers (by DOI) the query retrieves in OpenAlex."""
    if not gold_dois:
        return {"n": 0}
    q = boolean_query(blocks)
    found: set[str] = set()
    indexed: set[str] = set()
    for i in range(0, len(gold_dois), 50):
        flt = "doi:" + "|".join(gold_dois[i:i + 50])
        _, works = probe(client, q, year_from, year_to, n=50, extra_filter=flt)
        found |= {_doi(w) for w in works}
        data = client.get_json(OPENALEX, _oa_auth({"filter": flt, "per_page": 50, "select": "id,doi,publication_year"}))
        indexed |= {_doi(w) for w in data.get("results") or []}
    gold = [d.lower() for d in gold_dois]
    in_index = [d for d in gold if d in indexed]
    missed = [d for d in in_index if d not in found]
    n = len(in_index)
    return {"n": len(gold), "indexed": n, "found": n - len(missed),
            "recall": round((n - len(missed)) / n, 3) if n else None, "missed": missed,
            "not_in_openalex": [d for d in gold if d not in indexed]}


def _doi(w: dict[str, Any]) -> str:
    return (w.get("doi") or "").replace("https://doi.org/", "").lower()
