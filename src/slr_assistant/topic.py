"""From a topic sentence to a ranked, screened literature set: the one-command live search.

    slr topic "fake review detection with deep learning" --llm

Steps, each logged in the review database like their stand-alone commands:

1. draft a protocol from the topic (the local model when available, otherwise rules),
2. expand the search terms (variants, thesaurus, mined vocabulary, optional model proposals,
   live validation),
3. search OpenAlex, Semantic Scholar and arXiv (plus OpenAlex semantic search),
4. deduplicate, rank on the five dimensions and suggest screening decisions,
5. export the report.

The drafted protocol is a starting point for exploration mode; a formal review edits and
freezes it before searching.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .db import Store
from .llm.backend import LLMBackend
from .models import Mode, Protocol

Progress = Callable[[str], None]

PROTOCOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "research_questions": {"type": "array", "items": {"type": "string"}},
        "inclusion_criteria": {"type": "array", "items": {"type": "string"}},
        "exclusion_criteria": {"type": "array", "items": {"type": "string"}},
        "concept_blocks": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "domain": {"type": "string"},
    },
    "required": ["title", "research_questions", "concept_blocks"],
}

SYSTEM = (
    "You are an information specialist who plans systematic literature reviews in machine learning and AI. "
    "From a topic, draft a review protocol: a short title, one to three answerable research questions, "
    "inclusion and exclusion criteria, and concept blocks for a Boolean search. Terms inside a block are "
    "alternatives (OR), blocks are combined with AND. Make one block per concept the topic names (usually two, "
    "at most three); do not add a block the topic does not ask for, such as 'machine learning', because every "
    "extra block removes relevant papers. Give each block its synonyms, older and newer names and community jargon. "
    "Each term is a phrase authors really use, at most five words, no Boolean operators or quotes. Return JSON only."
)

_STOP = {"a", "an", "the", "of", "for", "in", "on", "with", "using", "via", "and", "or", "to", "by", "from", "based",
         "towards", "toward"}
_PREFIX = re.compile(r"^\s*(an?\s+)?((systematic|scoping|literature|rapid)\s+)*(review|survey|overview|mapping)\s+(of|on)\s+",
                     re.I)
_SPLIT = re.compile(r"\s*(?:,|;|:|\?|\(|\)|\band\b|\bfor\b|\bin\b|\bon\b|\busing\b|\bwith\b|\bvia\b|\bof\b|\bby\b"
                    r"|\binto\b|\bbetween\b|\bversus\b|\bvs\.?|\bfrom\b|\bamong\b|\bacross\b)\s*", re.I)
# chunks that name the review itself or are question words, not concepts
_GENERIC = re.compile(r"^(an?\s+)?((systematic|scoping|literature|rapid|mapping|umbrella|narrative|critical)\s+)*"
                      r"(review|survey|overview|mapping study|meta-?analysis|results?|evidence|decade|literature"
                      r"|state of the art|humans?|controlled studies|studies)$", re.I)
_QUESTION = re.compile(r"^(what|how|why|which)(\s+(far|much|many|well|often))?((\s+(is|are|do|does|can|we|it))*)"
                       r"((\s+(a|an|the))*)\s*", re.I)
_LEAD = re.compile(r"^(their|its|the|a|an|common|associated|comparative|current|existing|recent)\s+", re.I)


def _clean_term(t: str) -> str | None:
    t = re.sub(r"[\"()*]|\b(AND|OR|NOT)\b", " ", str(t))
    t = re.sub(r"\s+", " ", t).strip(" .,;:-").strip()
    if not t or len(t) > 60 or len(t.split()) > 5:
        return None
    return t


def rule_blocks(topic: str) -> list[list[str]]:
    """Concept blocks without a model: split the topic at prepositions/conjunctions."""
    chunks = [c for c in (x.strip() for x in _SPLIT.split(_PREFIX.sub("", topic))) if c]
    chunks = [" ".join(w for w in c.split() if w.lower() not in _STOP) for c in chunks]
    chunks = [_QUESTION.sub("", c).strip() for c in chunks]
    chunks = [c for c in chunks if c and not _GENERIC.match(c) and not c.isdigit()]
    chunks = [_LEAD.sub("", c) for c in chunks]
    if len(chunks) == 1 and len(chunks[0].split()) >= 2:  # "fake review detection" -> fake review AND detection
        words = chunks[0].split()
        chunks = [" ".join(words[:-1]), words[-1]]
    return [[c] for c in chunks[:3]] or [[topic.strip()]]


def rule_protocol(topic: str, year_from: int | None = None, year_to: int | None = None) -> Protocol:
    t = topic.strip().rstrip(".")
    return Protocol(
        title=t[:1].upper() + t[1:],
        research_questions=[f"Which methods have been proposed for {t}, and how well do they perform?",
                            f"How are studies on {t} evaluated (datasets, metrics, validation design)?"],
        inclusion_criteria=[f"primary study on {t}", "reports a quantitative evaluation"],
        exclusion_criteria=["no empirical evaluation", "not in English"],
        search_terms=rule_blocks(t), year_from=year_from, year_to=year_to,
    )


def draft_protocol(topic: str, backend: LLMBackend | None = None, year_from: int | None = None,
                   year_to: int | None = None, log: Progress = lambda s: None) -> tuple[Protocol, str]:
    """Protocol for a topic and who drafted it ('llm:<model>' or 'rules')."""
    if backend is not None:
        try:
            raw = backend.complete_json(SYSTEM, f"Topic: {topic}", PROTOCOL_SCHEMA)
            blocks = [[t for t in (_clean_term(x) for x in b) if t] for b in raw.get("concept_blocks") or []
                      if isinstance(b, list)]
            blocks = [list(dict.fromkeys(b))[:8] for b in blocks if b][:3]
            rqs = [str(q).strip() for q in raw.get("research_questions") or [] if str(q).strip()][:3]
            if blocks and rqs:
                p = Protocol(
                    title=str(raw.get("title") or topic).strip()[:200], research_questions=rqs,
                    inclusion_criteria=[str(x) for x in raw.get("inclusion_criteria") or []][:6],
                    exclusion_criteria=[str(x) for x in raw.get("exclusion_criteria") or []][:6],
                    search_terms=blocks, domain=(str(raw.get("domain") or "").strip() or None),
                    year_from=year_from, year_to=year_to)
                return p, getattr(backend, "name", "llm")
            log("model returned no usable concept blocks; using rules")
        except Exception as e:  # malformed JSON, timeout, model missing
            log(f"model could not draft the protocol ({str(e)[:120]}); using rules")
    return rule_protocol(topic, year_from, year_to), "rules"


def run_topic(store: Store, topic: str, *, backend: LLMBackend | None = None, client: Any = None,
              sources: tuple[str, ...] = ("openalex", "semantic_scholar", "arxiv"), semantic: bool = True,
              expand_terms: bool = True, max_per_source: int = 100, year_from: int | None = None,
              year_to: int | None = None, out_dir: str | None = None, max_checks: int = 40,
              log: Progress = lambda s: None) -> dict[str, Any]:
    from . import dedup as D
    from . import protocol as P
    from . import ranking as R
    from . import screening as S
    from .search.http import PoliteClient
    from .search.run import run_database_search, run_semantic_search

    client = client or PoliteClient()
    if not store.project():
        store.init_project(topic[:120], Mode.EXPLORATION.value)
    log("drafting the protocol")
    proto, drafted_by = draft_protocol(topic, backend, year_from, year_to, log)
    version = P.save_protocol(store, proto, note=f"drafted from topic by {drafted_by}: {topic}")
    store.audit("topic.protocol", "protocol", version, topic=topic, drafted_by=drafted_by)
    result: dict[str, Any] = {"topic": topic, "protocol_drafted_by": drafted_by, "protocol": proto.model_dump(
        include={"title", "research_questions", "search_terms"})}
    if expand_terms:
        from .terms.expand import expand

        log("expanding search terms (live validation on OpenAlex)")
        try:
            ex = expand(store, client=client, backend=backend, online=True, max_checks=max_checks, log=log)
            result["terms"] = {k: ex.get(k) for k in ("accepted", "rejected", "proposed") if k in ex}
        except Exception as e:
            result["terms"] = {"error": str(e)[:300]}
            log(f"term expansion failed: {str(e)[:120]}")
        result["protocol"]["search_terms"] = P.current_protocol(store).search_terms
    searches = []
    for src in sources:
        log(f"searching {src}")
        try:
            searches.append(run_database_search(store, src, client=client, max_results=max_per_source))
        except Exception as e:  # a failed source is logged and reported, the rest continue
            searches.append({"source": src, "error": str(e)[:300]})
    if semantic:
        log("searching openalex (semantic)")
        try:
            searches.append(run_semantic_search(store, client=client, max_results=min(50, max_per_source)))
        except Exception as e:
            searches.append({"source": "openalex_semantic", "error": str(e)[:300]})
    result["searches"] = [{k: v for k, v in s.items() if k in ("source", "n", "error", "parts")} for s in searches]
    log("deduplicating, ranking, suggesting screening decisions")
    result["dedup"] = D.dedup(store)
    R.rank_all(store)
    result["screening_suggestions"] = S.suggest(store)
    top = R.ranked(store, "relevance", 0, limit=15)
    result["top"] = [{"report_id": r["id"], "title": r["title"], "year": r.get("year"),
                      "relevance": round(r["score"], 3)} for r in top]
    if out_dir:
        from .export.report import export_all

        log("writing the report")
        result["report"] = export_all(store, out_dir)["report.html"]
    return result
