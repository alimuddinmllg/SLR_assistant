"""Search-strategy checks modelled on PRESS 2015 (Peer Review of Electronic Search Strategies).

PRESS elements covered: translation of the research question into concepts, Boolean structure,
text-word coverage (synonyms, spelling variants, acronyms, plurals), redundancy, and limits.
Each finding has a level (error / warning / info) and a fix.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from ..models import Protocol
from ..protocol import arxiv_query, boolean_query
from .lexical import ACRONYMS, covered_by, lexical_variants, norm

GENERIC_ALONE = {"model", "models", "system", "systems", "attack", "attacks", "security", "data", "learning",
                 "detection", "analysis", "method", "approach", "evaluation", "network", "networks", "ai", "text"}
URL_LIMITS = {"openalex": 6000, "semantic_scholar": 4000, "arxiv": 3000}


def lint(proto: Protocol, gold: list[str] | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(level: str, block: int | None, msg: str, fix: str) -> None:
        out.append({"level": level, "block": block, "issue": msg, "fix": fix})

    blocks = proto.search_terms
    if not blocks:
        add("error", None, "no concept blocks", "add search_terms: one block per concept of the research question")
        return out
    if len(blocks) == 1:
        add("warning", 0, "only one concept block: the search is not focused",
            "split the question into 2-4 concepts (e.g. attack, carrier, task) and AND them")
    if len(blocks) > 4:
        add("warning", None, f"{len(blocks)} concept blocks: every extra AND lowers recall",
            "keep 2-4 blocks; move outcome/method details to screening criteria")
    for bi, block in enumerate(blocks):
        terms = [t for t in block if t.strip()]
        if len(terms) < 3:
            add("warning", bi, f"block {bi} has {len(terms)} term(s): synonyms are probably missing",
                "run `slr terms expand` to add synonyms, variants and terms used by relevant papers")
        seen: dict[str, str] = {}
        for t in terms:
            k = norm(t)
            if k in seen:
                add("info", bi, f"'{t}' duplicates '{seen[k]}'", "remove one of them")
            seen[k] = t
            cov = covered_by(t, [x for x in terms if x != t])
            if cov and len(norm(cov).split()) == len(k.split()):
                add("info", bi, f"'{t}' and '{cov}' share a word stem: stemming sources match both",
                    "keep both only if you also search sources that do not stem")
            elif cov:
                add("info", bi, f"'{t}' is redundant: every record with it also contains '{cov}'",
                    "remove it to keep the query short (it changes nothing)")
            missing = [v for v, kind in lexical_variants(t) if kind in ("spelling", "compound", "acronym_expansion")
                       and norm(v) not in {norm(x) for x in terms}]
            if missing:
                add("warning", bi, f"'{t}': variant(s) not searched: {', '.join(missing)}",
                    "add them (spelling and compound variants are not matched by stemming)")
            if t.strip().upper() in {a.upper() for a in ACRONYMS} and len(t.strip()) < 3:
                add("warning", bi, f"'{t}' is a short acronym and matches unrelated meanings",
                    "search the spelled-out form instead, or keep it only with strict AND blocks")
            if k in GENERIC_ALONE and len(terms) <= 2:
                add("info", bi, f"'{t}' is very general", "check the validated hit count; prefer specific phrases")
    # query length per source
    for src, limit in URL_LIMITS.items():
        q = arxiv_query(blocks) if src == "arxiv" else boolean_query(blocks)
        n = len(quote(q))
        if n > limit:
            add("info", None, f"{src}: query is {n} characters when encoded (limit ~{limit})",
                "it will be split into several logged sub-queries automatically")
    if not gold:
        add("warning", None, "no known-relevant papers (gold set) recorded",
            "add 10-20 papers you know must be found (`slr gate gold`); expansion uses them to find missing terms "
            "and to measure recall")
    if proto.year_from and proto.year_to and proto.year_to < proto.year_from:
        add("error", None, "year_to is before year_from", "fix the date limits")
    return out
