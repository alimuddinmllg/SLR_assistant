"""Mine the vocabulary of relevant papers that the current query would miss.

Idea: a relevant paper that matches every concept block except one must name that concept
with words the block does not contain yet. Phrases that are frequent in papers missing block b,
rare in papers matching block b ("substitutes"), and used in the same contexts as b's terms
(distributional similarity) are strong synonym candidates for b.

Relevant papers come from: the gold/seed set, papers citing or cited by the seeds, OpenAlex
semantic search on the research questions, and the pilot query itself. Their OpenAlex keywords
are used as extra candidate phrases.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from ..text import STOP
from .lexical import contains_phrase, covered_by, norm

GENERIC = set(["model", "models", "system", "systems", "framework", "frameworks", "performance", "task", "tasks", "data", "work", "works", "existing", "various", "different", "several", "significant", "significantly", "effective", "effectively", "novel", "state", "art", "however", "furthermore", "moreover", "achieve", "achieves", "achieved", "demonstrate", "demonstrates", "experiments", "experimental", "evaluation", "evaluate", "evaluated", "evaluating", "analysis", "large", "small", "high", "low", "first", "second", "two", "three", "one", "recent", "recently", "paper", "papers", "article", "research", "researchers", "present", "presents", "introduce", "introduces", "including", "include", "includes", "provide", "provides", "problem", "problems", "challenge", "challenges", "important", "key", "well", "many", "much", "often", "even", "still", "yet", "without", "within", "across", "while", "thus", "therefore", "since", "due", "further", "number", "set", "make", "makes", "made", "way", "ways", "new", "current", "future", "potential", "specific", "general", "generally", "common", "commonly", "real", "world", "time", "level", "levels", "process", "processes", "type", "types", "case", "cases", "example", "examples", "application", "applications", "technique", "techniques", "technology", "technologies", "tool", "tools", "area", "areas", "field", "fields", "domain", "domains", "scenario", "scenarios", "setting", "settings", "range", "wide", "widely", "increasing", "increasingly", "growing", "rapid", "rapidly", "lead", "leads", "leading", "able", "ability", "use", "uses", "used", "using", "outperform", "outperforms", "compared", "comparison", "baseline", "baselines", "accuracy", "score", "scores", "rate", "rates", "approach", "approaches", "method", "methods", "study", "studies", "result", "results", "show", "shows", "shown", "find", "finds", "found", "based", "propose", "proposed", "proposes", "other", "others", "both", "each", "all", "any", "some", "via", "per", "like", "across", "upon", "whether", "whose", "then", "them", "there", "here", "have", "has", "had", "will", "would", "should", "must", "being", "been", "also", "only", "about", "after", "before", "during", "against", "toward", "towards", "among", "very", "more", "most", "less"])
_BOUNDARY = re.compile(r"[.,;:!?()\[\]{}\"“”'’/|]+")


@dataclass
class Doc:
    key: str
    title: str
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    origin: str = "pilot"
    weight: float = 1.0
    doi: str | None = None

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}"


def doc_from_openalex(w: dict[str, Any], origin: str, weight: float) -> Doc:
    from ..search.connectors import _openalex_abstract

    kws = [k.get("display_name", "") for k in (w.get("keywords") or []) if k.get("display_name")]
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower() or None
    return Doc(key=(w.get("id") or "").rsplit("/", 1)[-1] or (doi or w.get("display_name", "")),
               title=w.get("display_name") or w.get("title") or "",
               abstract=_openalex_abstract(w.get("abstract_inverted_index")) or "",
               keywords=kws, origin=origin, weight=weight, doi=doi)


def chunks(text: str) -> set[str]:
    """Whole word runs between punctuation/stop words (a phrase used on its own somewhere)."""
    out: set[str] = set()
    for seg in _BOUNDARY.split(text):
        cur: list[str] = []
        for w in [*norm(seg).split(), "the"]:
            if w in STOP or w.isdigit():
                if cur:
                    out.add(" ".join(cur))
                cur = []
            else:
                cur.append(w)
    return out


def phrases(text: str, max_n: int = 3) -> set[str]:
    """Candidate noun-phrase-like n-grams: split at punctuation and stop words."""
    out: set[str] = set()
    for seg in _BOUNDARY.split(text):
        words = norm(seg).split()
        chunk: list[str] = []
        for w in [*words, "the"]:  # sentinel flushes the last chunk
            if w in STOP or w.isdigit():
                for i in range(len(chunk)):
                    for n in range(1, max_n + 1):
                        g = chunk[i:i + n]
                        if len(g) < n:
                            break
                        if g[0] in GENERIC or g[-1] in GENERIC or all(x in GENERIC for x in g):
                            continue
                        if n == 1 and (len(g[0]) < 4 or not g[0].isalpha()):
                            continue
                        out.add(" ".join(g))
                chunk = []
            else:
                chunk.append(w)
    return out


_ACRO_DEF = re.compile(r"([A-Za-z][A-Za-z\- ]{4,80}?)\s*\(([A-Z][A-Za-z0-9]{1,9}s?)\)")


def acronym_definitions(text: str) -> list[tuple[str, str]]:
    """'indirect prompt injection (IPI)' -> ('indirect prompt injection', 'IPI'), initials checked."""
    out = []
    for m in _ACRO_DEF.finditer(text):
        long_words, short = m.group(1).split(), m.group(2)
        letters = [c for c in short.rstrip("s") if c.isupper()]
        if len(letters) < 2:
            continue
        cand = long_words[-len(letters):]
        if len(cand) == len(letters) and all(w[0].upper() == c for w, c in zip(cand, letters, strict=True)):
            out.append((" ".join(cand).lower(), short))
    return out


def _context_vector(docs_norm: list[str], term: str, window: int = 4) -> Counter[str]:
    t = norm(term)
    vec: Counter[str] = Counter()
    if not t:
        return vec
    tw = set(t.split())
    pat = re.compile(r"\b" + re.escape(t) + r"(?:s|es)?\b")
    for d in docs_norm:
        if t not in d:
            continue
        words = d.split()
        joined_idx = [m.start() for m in pat.finditer(d)]
        if not joined_idx:
            continue
        # map char offsets to word offsets
        starts, pos = [], 0
        for w in words:
            starts.append(pos)
            pos += len(w) + 1
        for ci in joined_idx:
            wi = max(i for i, s in enumerate(starts) if s <= ci)
            lo, hi = max(0, wi - window), min(len(words), wi + len(tw) + window)
            for w in words[lo:wi] + words[wi + len(tw):hi]:
                if w not in STOP and w not in GENERIC and w not in tw and len(w) > 2:
                    vec[w] += 1
    return vec


def _cos(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def block_matches(text_norm: str, blocks: list[list[str]]) -> list[bool]:
    return [any(contains_phrase(text_norm, t) for t in block) for block in blocks]


def mine(blocks: list[list[str]], docs: list[Doc], top_k: int = 15, min_support: float = 2.0,
         min_ratio: float = 1.5) -> list[dict[str, Any]]:
    """Return ranked substitute-term candidates per block with the statistics behind each score."""
    if not blocks or not docs:
        return []
    # dedupe docs by key, keep the highest weight
    best: dict[str, Doc] = {}
    for d in docs:
        if d.key not in best or d.weight > best[d.key].weight:
            best[d.key] = d
    docs = list(best.values())
    norms = [norm(d.text) for d in docs]
    hits = [block_matches(n, blocks) for n in norms]
    standalone: set[str] = set()
    for d in docs:
        standalone |= chunks(d.text) | {norm(k) for k in d.keywords}
    doc_phr = []
    for d in docs:
        ps = phrases(d.text)
        ps |= {norm(k) for k in d.keywords if norm(k)}
        doc_phr.append(ps)
    all_terms = [t for b in blocks for t in b]
    out: list[dict[str, Any]] = []
    for bi, block in enumerate(blocks):
        has = [i for i, h in enumerate(hits) if h[bi]]
        miss_w: dict[int, float] = {}
        for i, h in enumerate(hits):
            if h[bi]:
                continue
            others = [h[j] for j in range(len(blocks)) if j != bi]
            near = all(others)
            miss_w[i] = docs[i].weight * (1.0 if near else 0.35)
        total_miss = sum(miss_w.values())
        if total_miss <= 0:
            continue
        sup: dict[str, float] = defaultdict(float)
        sup_n: Counter[str] = Counter()
        examples: dict[str, list[str]] = defaultdict(list)
        for i, w in miss_w.items():
            for p in doc_phr[i]:
                sup[p] += w
                sup_n[p] += 1
                if len(examples[p]) < 3:
                    examples[p].append(docs[i].title[:140])
        has_n: Counter[str] = Counter()
        for i in has:
            has_n.update(doc_phr[i])
        block_ctx: Counter[str] = Counter()
        for t in block:
            block_ctx.update(_context_vector(norms, t))
        eps = 1.0 / (len(docs) + 2)
        scored: list[dict[str, Any]] = []
        for p, s in sup.items():
            if s < min_support and not (sup_n[p] >= 1 and s >= min_support / 2 and len(p.split()) > 1):
                continue
            if any(norm(t) == p for t in all_terms) or covered_by(p, all_terms):
                continue  # already searched (or contains a searched phrase)
            if any(contains_phrase(norm(t), p) for t in all_terms):
                continue  # a fragment of an existing term (e.g. 'injection'): broader, not a substitute
            f_miss = s / total_miss
            f_has = has_n[p] / len(has) if has else 0.0
            ratio = (f_miss + eps) / (f_has + eps)
            if ratio < min_ratio:
                continue
            n_words = len(p.split())
            if n_words == 1 and s < 1.5 * min_support:
                continue  # single words need more support: they are usually too general
            ctx = _cos(_context_vector(norms, p), block_ctx)
            score = math.log(ratio) * math.log1p(s) * (0.4 + ctx) * (1 + 0.35 * min(n_words - 1, 2))
            scored.append({"block": bi, "term": p, "score": round(score, 4), "support": round(s, 2),
                           "n_docs": sup_n[p], "ratio": round(ratio, 2), "context_sim": round(ctx, 3),
                           "examples": examples[p]})
        # C-value style nesting: drop a phrase when a longer phrase containing it has nearly the same support
        by_term = {c["term"]: c for c in scored}
        for c in scored:
            longer = [o for o in scored if o is not c and len(o["term"]) > len(c["term"])
                      and contains_phrase(o["term"], c["term"]) and o["support"] >= 0.8 * c["support"]]
            if longer and c["term"] not in standalone:
                c["nested_in"] = max(longer, key=lambda o: o["support"])["term"]
        scored = [c for c in scored if "nested_in" not in c or c["nested_in"] not in by_term]
        scored.sort(key=lambda x: -x["score"])
        # drop candidates covered by a higher-ranked candidate of the same block
        kept: list[dict[str, Any]] = []
        for c in scored:
            if covered_by(c["term"], [k["term"] for k in kept]):
                continue
            kept.append(c)
            if len(kept) >= top_k:
                break
        out += kept
    return out


def mined_acronyms(blocks: list[list[str]], docs: list[Doc]) -> list[dict[str, Any]]:
    """Acronyms that the corpus defines for a phrase already in a block."""
    found: dict[tuple[int, str], dict[str, Any]] = {}
    for d in docs:
        for long, short in acronym_definitions(d.text):
            for bi, block in enumerate(blocks):
                if any(norm(t) == norm(long) for t in block) and not any(t.strip() == short for t in block):
                    k = (bi, short)
                    found.setdefault(k, {"block": bi, "term": short, "expands": long, "n_docs": 0})
                    found[k]["n_docs"] += 1
    return [v for v in found.values() if len(v["term"].rstrip("s")) >= 3]
