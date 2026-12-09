"""Search-term expansion run: collect candidates, validate them live, decide, log, apply.

    slr terms expand            # everything automatic; accepted terms become a new protocol version
    slr terms list / accept / reject / add / apply / report / lint

Every candidate is stored with where it came from (lexical rule, thesaurus, mined from which
papers, local model), the live checks behind the decision, and who decided. The report is the
"search strategy development" appendix that PRISMA-S item 8-10 reviewers ask for.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..db import Store
from ..llm.backend import LLMBackend
from ..models import Protocol
from ..protocol import ProtocolError, boolean_query, current_protocol, latest_version, save_protocol
from ..search import connectors as C
from ..search.http import PoliteClient
from ..search.normalize import norm_doi
from . import lexical as L
from . import llm as TL
from . import mining as M
from . import validate as V

CLOSENESS = ["spelling", "compound", "acronym_expansion", "synonym", "acronym", "narrower", "related", "mined",
             "broader"]

Progress = Callable[[str], None]


def _rank(rel: str) -> int:
    return CLOSENESS.index(rel) if rel in CLOSENESS else len(CLOSENESS)


class _Pool:
    """Candidates keyed by (block, normalised term); merging keeps every origin."""

    def __init__(self, blocks: list[list[str]]):
        self.blocks = blocks
        self.items: dict[tuple[int, str], dict[str, Any]] = {}
        self.skipped: list[dict[str, Any]] = []

    def add(self, block: int, term: str, relation: str, origin: dict[str, Any], score: float = 0.0) -> None:
        term = " ".join(term.split())
        if not term or block < 0 or block >= len(self.blocks):
            return
        k = L.norm(term)
        all_terms = [t for b in self.blocks for t in b]
        if k in {L.norm(t) for t in self.blocks[block]}:
            return
        in_other = [j for j, b in enumerate(self.blocks) if j != block and k in {L.norm(t) for t in b}]
        if in_other:
            self.skipped.append({"block": block, "term": term, "why": f"already in block {in_other[0]}"})
            return
        cov = L.covered_by(term, all_terms)
        if cov:
            self.skipped.append({"block": block, "term": term, "why": f"covered by '{cov}' (adds nothing)"})
            return
        cur = self.items.get((block, k))
        if cur is None:
            self.items[(block, k)] = {"block": block, "term": term, "relation": relation, "origins": [origin],
                                      "score": score}
        else:
            cur["origins"].append(origin)
            cur["score"] = max(cur["score"], score)
            if _rank(relation) < _rank(cur["relation"]):
                cur["relation"] = relation

    def values(self) -> list[dict[str, Any]]:
        return list(self.items.values())


# --------------------------------------------------------------------------- seeds / corpus

def seed_dois(store: Store, extra: list[str] | None = None) -> list[str]:
    from ..gate import meta_get

    out: list[str] = []
    for g in (meta_get(store, "gold_set") or []) + (extra or []):
        d = norm_doi(g)
        if d and d not in out:
            out.append(d)
    rows = store.query("SELECT DISTINCT r.doi FROM screening s JOIN report r ON r.id=s.report_id "
                       "WHERE s.decision='include' AND s.is_suggestion=0 AND r.doi IS NOT NULL")
    for r in rows:
        d = norm_doi(r["doi"])
        if d and d not in out:
            out.append(d)
    return out


def build_corpus(client: PoliteClient, proto: Protocol, seeds: list[str], log: Progress,
                 semantic: bool = True) -> tuple[list[M.Doc], dict[str, Any]]:
    docs: list[M.Doc] = []
    stats: dict[str, Any] = {}
    y0, y1 = proto.year_from, proto.year_to

    def take(name: str, fn: Callable[..., list[dict[str, Any]]], weight: float, **kw: Any) -> list[dict[str, Any]]:
        try:
            works = fn(client, **kw)
        except Exception as e:  # each corpus source is optional
            stats[name] = f"failed: {str(e)[:150]}"
            log(f"  {name}: failed ({str(e)[:80]})")
            return []
        docs.extend(M.doc_from_openalex(w, name, weight) for w in works)
        stats[name] = len(works)
        log(f"  {name}: {len(works)} papers")
        return works

    seed_works: list[dict[str, Any]] = []
    if seeds:
        for i in range(0, len(seeds), 50):
            seed_works += take("seed", C.openalex_works, 3.0, filter_="doi:" + "|".join(seeds[i:i + 50]), max_results=50)
        ids = [(w.get("id") or "").rsplit("/", 1)[-1] for w in seed_works if w.get("id")]
        if ids:
            take("citing_seeds", C.openalex_works, 1.0, filter_="cites:" + "|".join(ids[:50]),
                 year_from=y0, year_to=y1, max_results=100)
            refs = list(dict.fromkeys(r.rsplit("/", 1)[-1] for w in seed_works for r in (w.get("referenced_works") or [])))
            if refs:
                take("seed_references", C.openalex_works, 0.7, filter_="openalex_id:" + "|".join(refs[:100]),
                     max_results=100)
    if semantic:
        for qi, rq in enumerate(proto.research_questions):
            take(f"semantic_rq{qi + 1}", C.openalex_works, 1.0, semantic=f"{proto.title}. {rq}",
                 year_from=y0, year_to=y1, max_results=50)
    take("pilot_query", C.openalex_works, 0.5, search=boolean_query(proto.search_terms),
         year_from=y0, year_to=y1, max_results=100)
    return docs, stats


# --------------------------------------------------------------------------- the run

def expand(store: Store, client: PoliteClient | None = None, backend: LLMBackend | None = None, *,
           online: bool = True, mine: bool = True, semantic: bool = True, validate: bool = True,
           auto_apply: bool = True, thesaurus: str | None = None, seeds: list[str] | None = None,
           max_checks: int = 60, per_block: int = 15, policy: V.Policy | None = None,
           log: Progress = lambda s: None) -> dict[str, Any]:
    proto = current_protocol(store)
    latest = latest_version(store)
    assert latest is not None
    blocks = [list(b) for b in proto.search_terms]
    policy = policy or V.Policy()
    if online and client is None:
        client = PoliteClient()
    settings = {"online": online, "mine": mine, "semantic": semantic, "validate": validate, "llm": getattr(backend, "name", None),
                "thesaurus": thesaurus, "max_checks": max_checks, "policy": policy.__dict__}
    run_id = store.insert("term_run", protocol_version=latest["version"], settings=settings)
    stats: dict[str, Any] = {}
    pool = _Pool(blocks)

    # 1 lexical variants
    for bi, block in enumerate(blocks):
        for t in block:
            for v, kind in L.lexical_variants(t):
                pool.add(bi, v, kind, {"source": f"lexical:{kind}", "from": t})
    # 2 thesaurus
    concepts = L.load_thesaurus(thesaurus)
    for bi, block in enumerate(blocks):
        for t in block:
            for cand, rel, concept in L.thesaurus_matches(t, concepts):
                pool.add(bi, cand, rel, {"source": "thesaurus", "concept": concept, "from": t})
    log(f"variants + thesaurus: {len(pool.items)} candidates")

    # 3 corpus mining
    seeds_l = seed_dois(store, seeds)
    stats["seeds"] = len(seeds_l)
    mined: list[dict[str, Any]] = []
    if online and mine and client is not None:
        log(f"mining vocabulary of relevant papers ({len(seeds_l)} seed papers)")
        docs, cstats = build_corpus(client, proto, seeds_l, log, semantic=semantic)
        stats["corpus"] = cstats
        stats["corpus_docs"] = len(docs)
        mined = M.mine(blocks, docs, top_k=per_block)
        for a in M.mined_acronyms(blocks, docs):
            pool.add(a["block"], a["term"], "acronym", {"source": "mined:acronym", "expands": a["expands"],
                                                        "n_docs": a["n_docs"]})
        stats["corpus_texts"] = [d.text for d in docs if d.origin in ("seed", "semantic_rq1")][:60]
    # 4 local model
    if backend is not None:
        try:
            labels = TL.judge(backend, proto, mined) if mined else {}
            for i, m in enumerate(mined):
                m["llm_relation"] = labels.get(i)
            for prop in TL.propose(backend, proto, per_block=per_block):
                pool.add(prop["block"], prop["term"], prop["relation"],
                         {"source": "llm", "model": backend.name, "why": prop["why"]})
            store.insert("ai_use", stage="search strategy", tool="slr terms expand", model=backend.name,
                         purpose="propose search terms per concept block and label mined phrases",
                         human_oversight="every term validated against OpenAlex and logged; reviewer can accept/reject")
        except Exception as e:  # model offline: expansion continues without it
            stats["llm_error"] = str(e)[:200]
            log(f"local model unavailable: {str(e)[:80]}")
    for m in mined:
        rel = m.get("llm_relation") or "mined"
        origin = {"source": "mined", **{k: m[k] for k in ("support", "n_docs", "ratio", "context_sim", "examples")}}
        if rel == "unrelated":
            pool.skipped.append({"block": m["block"], "term": m["term"], "why": "model: does not name this concept"})
            continue
        pool.add(m["block"], m["term"], rel, origin, m["score"])
    cands = sorted(pool.values(), key=lambda c: (_rank(c["relation"]), -c["score"]))
    log(f"{len(cands)} candidates after merging; {len(pool.skipped)} skipped as redundant")

    # 5 live validation
    checks: dict[int, dict[str, Any] | None] = {}
    if online and validate and client is not None and cands:
        try:
            base_count, base_works = V.probe(client, boolean_query(blocks), proto.year_from, proto.year_to)
            ref = [proto.title, *proto.research_questions, *proto.inclusion_criteria, *stats.get("corpus_texts", [])]
            topic = V.Topicality(ref)
            base_sim = topic.mean_similarity([V._text(w) for w in base_works])
            stats["base_count"] = base_count
            log(f"base query: {base_count} records in OpenAlex; validating up to {max_checks} candidates")
            for i, c in enumerate(cands[:max_checks]):
                checks[i] = V.check_candidate(client, blocks, c["block"], c["term"], proto.year_from, proto.year_to,
                                              base_count, base_sim, topic)
        except Exception as e:
            stats["validation_error"] = str(e)[:200]
            log(f"validation unavailable: {str(e)[:80]}")
    stats.pop("corpus_texts", None)

    # 6 decide + store
    counts = {"accepted": 0, "rejected": 0, "proposed": 0}
    for i, c in enumerate(cands):
        ck = checks.get(i)
        if i >= max_checks and online and validate and "base_count" in stats:
            status, reason = ("proposed", "not validated (check budget reached); run again with --max-checks")
            if c["relation"] in ("spelling", "compound", "acronym_expansion"):
                status, reason = "accepted", f"{c['relation']} variant, accepted without validation (budget)"
        else:
            status, reason = policy.decide(c["relation"], ck)
        counts[status] += 1
        store.insert("term_candidate", term_run_id=run_id, block=c["block"], term=c["term"], relation=c["relation"],
                     origins=c["origins"], score=round(c["score"], 4), checks=ck, status=status, reason=reason,
                     decided_by="auto")
    stats.update(counts=counts, skipped=pool.skipped[:200])
    store.update("term_run", run_id, stats=stats)
    store.audit("terms.expand", "term_run", run_id, counts=counts)
    log(f"accepted {counts['accepted']}, rejected {counts['rejected']}, needs review {counts['proposed']}")

    result: dict[str, Any] = {"run_id": run_id, **counts, "base_count": stats.get("base_count")}
    if auto_apply:
        try:
            result["applied"] = apply(store, run_id, client=client if (online and validate) else None, log=log)
        except ProtocolError as e:
            result["applied"] = {"error": str(e)}
    return result


# --------------------------------------------------------------------------- review + apply

def latest_run(store: Store) -> int | None:
    v = store.scalar("SELECT max(id) FROM term_run")
    return int(v) if v is not None else None


def decide(store: Store, candidate_id: int, status: str, reviewer: str, reason: str | None = None) -> None:
    if status not in ("accepted", "rejected", "proposed"):
        raise ValueError("status must be accepted, rejected or proposed")
    c = store.get("term_candidate", candidate_id)
    if c is None:
        raise ValueError(f"no term candidate {candidate_id}")
    store.update("term_candidate", candidate_id, status=status, decided_by=reviewer,
                 reason=reason or f"{status} by {reviewer}")
    store.audit("terms.decide", "term_candidate", candidate_id, actor=reviewer, status=status, reason=reason)


def add_manual(store: Store, block: int, term: str, reviewer: str) -> int:
    proto = current_protocol(store)
    if not 0 <= block < len(proto.search_terms):
        raise ValueError(f"block must be 0..{len(proto.search_terms) - 1}")
    run_id = latest_run(store)
    if run_id is None:
        latest = latest_version(store)
        run_id = store.insert("term_run", protocol_version=latest["version"] if latest else 0, settings={"manual": True})
    existing = store.one("SELECT id FROM term_candidate WHERE term_run_id=? AND block=? AND term=?",
                         (run_id, block, term.strip()))
    if existing:
        decide(store, existing["id"], "accepted", reviewer, f"added by {reviewer}")
        return int(existing["id"])
    cid = store.insert("term_candidate", term_run_id=run_id, block=block, term=term.strip(), relation="manual",
                       origins=[{"source": "manual", "by": reviewer}], status="accepted", decided_by=reviewer,
                       reason=f"added by {reviewer}")
    store.audit("terms.add", "term_candidate", cid, actor=reviewer, block=block, term=term)
    return cid


def apply(store: Store, run_id: int | None = None, note: str | None = None, client: PoliteClient | None = None,
          log: Progress = lambda s: None) -> dict[str, Any]:
    """Write accepted terms into a new protocol version (a deviation if the protocol is frozen)."""
    run_id = run_id or latest_run(store)
    if run_id is None:
        raise ProtocolError("no term expansion run yet: `slr terms expand`")
    proto = current_protocol(store)
    blocks = [list(b) for b in proto.search_terms]
    acc = store.query("SELECT * FROM term_candidate WHERE term_run_id=? AND status='accepted' ORDER BY block, id",
                      (run_id,))
    added = []
    for c in acc:
        b = blocks[c["block"]]
        if L.norm(c["term"]) in {L.norm(t) for t in b} or L.covered_by(c["term"], b):
            continue
        b.append(c["term"])
        added.append({"block": c["block"], "term": c["term"]})
    if not added:
        return {"version": latest_version(store)["version"], "added": 0}  # type: ignore[index]
    out: dict[str, Any] = {"added": len(added), "terms": added}
    seeds = seed_dois(store)
    if client is not None and seeds:
        try:
            before = V.gold_recall_live(client, proto.search_terms, seeds, proto.year_from, proto.year_to)
            after = V.gold_recall_live(client, blocks, seeds, proto.year_from, proto.year_to)
            out["gold_recall"] = {"before": before, "after": after}
            log(f"known-paper recall: {before.get('recall')} -> {after.get('recall')}")
        except Exception as e:
            out["gold_recall"] = {"error": str(e)[:200]}
    new = proto.model_copy(update={"search_terms": blocks})
    note = note or (f"search-term expansion run {run_id}: +{len(added)} terms" if not latest_version(store)["frozen"]  # type: ignore[index]
                    else None)
    v = save_protocol(store, new, note)
    store.update("term_run", run_id, applied_version=v)
    out["version"] = v
    return out


# --------------------------------------------------------------------------- report

def strategy_report(store: Store, run_id: int | None = None) -> str:
    """Markdown appendix: how the search terms were developed, term by term."""
    run_id = run_id or latest_run(store)
    if run_id is None:
        return "# Search strategy development\n\nNo term expansion run recorded.\n"
    run = store.get("term_run", run_id) or {}
    rows = store.query("SELECT * FROM term_candidate WHERE term_run_id=? ORDER BY block, status, id", (run_id,))
    st = run.get("stats") or {}
    lines = ["# Search strategy development", "",
             f"Run {run_id} on protocol v{run.get('protocol_version')} ({run.get('created_at')}); "
             f"applied as protocol v{run.get('applied_version') or '-'}.",
             f"Seed papers: {st.get('seeds', 0)}. Corpus mined: {st.get('corpus_docs', 0)} papers "
             f"({', '.join(f'{k} {v}' for k, v in (st.get('corpus') or {}).items()) or 'none'}).",
             f"Base query hits (OpenAlex): {st.get('base_count', 'not checked')}.", "",
             "Candidates came from lexical rules (spelling, compounds, acronyms), a thesaurus, phrases mined from "
             "relevant papers that the query missed, and (when enabled) a local language model. Each was tested "
             "against OpenAlex: records it adds beyond the current block, and how close a sample of those records is "
             "to the review topic relative to the base query.", ""]
    for status in ("accepted", "proposed", "rejected"):
        sub = [r for r in rows if r["status"] == status]
        if not sub:
            continue
        lines += [f"## {status.capitalize()} ({len(sub)})", "", "| Block | Term | Relation | Origin | New records | Topicality | Decision |",
                  "|---|---|---|---|---|---|---|"]
        for r in sub:
            ck = r.get("checks") or {}
            origin = ", ".join(sorted({o.get("source", "?") for o in r.get("origins") or []}))
            lines.append(f"| {r['block']} | {r['term']} | {r['relation']} | {origin} | {ck.get('new_hits', '-')} | "
                         f"{ck.get('on_topic', '-')} | {r['decided_by']}: {(r.get('reason') or '').replace('|', '/')} |")
        lines.append("")
    return "\n".join(lines) + "\n"
