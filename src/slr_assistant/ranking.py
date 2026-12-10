"""Five separate ranking dimensions, each with its reasons. There is deliberately no combined score.

relevance        match to each RQ + inclusion criteria (BM25 over title/abstract), per RQ
recency          publication year, latest version date, preprint vs published
novelty          distance from the nearest earlier work in the corpus (claimed novelty listed as to-verify)
evidence_strength  passport aspects of the appraisal (test independence, leakage, baselines, uncertainty, artefacts)
project_potential  re-testable baseline, matching dataset, testable weakness, available artefacts
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from typing import Any

from .appraisal import final_ratings
from .db import Store, now
from .protocol import current_protocol, keywords
from .text import BM25, tfidf_vectors, tokens

DIMENSIONS = ("relevance", "recency", "novelty", "evidence_strength", "project_potential")
STRENGTH_ASPECTS = ("methodological_validity", "data_leakage", "dataset_bias", "baseline_selection",
                    "experimental_design", "statistical_significance", "reproducibility", "evaluation_metrics",
                    "generalisability")
RATING_VALUE = {"met": 1.0, "partly": 0.5, "not_met": 0.0, "not_reported": 0.0}


def _put(store: Store, report_id: int, rq: int, dim: str, score: float | None, reasons: list[str]) -> None:
    store.execute("INSERT OR REPLACE INTO rank_score(report_id,rq_index,dimension,score,reasons,computed_at) "
                  "VALUES (?,?,?,?,?,?)", (report_id, rq, dim, -1.0 if score is None else round(score, 4), reasons, now()))


def _nearest_prior(reports: list[dict], vecs: list[dict[str, float]],
                   exact_up_to: int = 600) -> list[tuple[float, int | None]]:
    """For each report, the most similar report that is not later and not the same study.

    Uses an inverted index, so only reports sharing a term are compared. Above ``exact_up_to``
    reports, terms found in more than 30 % of records are left out of the index: they carry
    little tf-idf weight and would make the search quadratic.
    """
    n = len(reports)
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for j, v in enumerate(vecs):
        for t, w in v.items():
            postings[t].append((j, w))
    max_df = n if n <= exact_up_to else max(50, int(0.3 * n))
    out: list[tuple[float, int | None]] = []
    for i, r in enumerate(reports):
        acc: dict[int, float] = defaultdict(float)
        for t, w in vecs[i].items():
            plist = postings[t]
            if len(plist) > max_df:
                continue
            for j, wj in plist:
                acc[j] += w * wj
        best, best_j = 0.0, None
        for j, s in acc.items():
            o = reports[j]
            if j == i or o["study_id"] == r["study_id"]:
                continue
            if r.get("year") and o.get("year") and o["year"] > r["year"]:
                continue
            if s > best or (s == best and best_j is not None and j < best_j):
                best, best_j = s, j
        out.append((best, best_j))
    return out


def rank_all(store: Store, today: date | None = None) -> dict[str, int]:
    proto = current_protocol(store)
    reports = store.query("SELECT * FROM report ORDER BY id")
    if not reports:
        return {"reports": 0}
    today = today or date.today()
    docs = [tokens(f"{r['title']} {r['title']} {r.get('abstract') or ''}") for r in reports]
    bm = BM25(docs)
    kw = tokens(" ".join(keywords(proto)))
    incl = tokens(" ".join(proto.inclusion_criteria))
    excl_terms = [tokens(c) for c in proto.exclusion_criteria]

    # relevance per RQ (normalised by the best score for that RQ so it is comparable within a RQ)
    for qi, rq in enumerate(proto.research_questions):
        q = tokens(rq) + kw
        raw = [bm.score(q, i) for i in range(len(reports))]
        top = max(raw) or 1.0
        for i, r in enumerate(reports):
            matched = sorted(set(q) & set(docs[i]))
            inc = sorted(set(incl) & set(docs[i]))
            reasons = [f"supports RQ{qi + 1}: matched {', '.join(matched[:8])}" if matched else f"no term overlap with RQ{qi + 1}"]
            if inc:
                reasons.append("inclusion terms: " + ", ".join(inc[:6]))
            for c, ct in zip(proto.exclusion_criteria, excl_terms, strict=True):
                # a negated criterion ("no evaluation", "not in English") cannot be shown by words that are present
                if re.match(r"\s*(no|not|non|without|lack|missing|absence|unavailable)", c, re.I):
                    continue
                if ct and len(set(ct) & set(docs[i])) >= max(1, len(set(ct)) // 2 + 1):
                    reasons.append(f"may meet exclusion criterion: {c}")
            if not r.get("abstract"):
                reasons.append("no abstract: title-only match, check manually")
            _put(store, r["id"], qi, "relevance", raw[i] / top, reasons)

    # recency
    for r in reports:
        y = r.get("year")
        if not y:
            _put(store, r["id"], -1, "recency", None, ["year unknown"])
            continue
        age = max(0, today.year - int(y))
        score = 1.0 / (1.0 + 0.35 * age)
        reasons = [f"published {y}", "preprint (not peer reviewed)" if r.get("pub_type") == "preprint"
                   else f"{r.get('pub_type') or 'unknown type'}: {r.get('venue') or 'venue unknown'}"]
        sib = store.query("SELECT id, pub_type, year FROM report WHERE study_id=? AND id!=?", (r["study_id"], r["id"]))
        if sib:
            reasons.append("other versions: " + ", ".join(f"report {s['id']} ({s['pub_type']}, {s['year']})" for s in sib))
        _put(store, r["id"], -1, "recency", score, reasons)

    # novelty: 1 - similarity to the closest *earlier* work in the corpus
    vecs = tfidf_vectors(docs)
    nearest = _nearest_prior(reports, vecs)
    for i, r in enumerate(reports):
        best, best_j = nearest[i]
        reasons = []
        if best_j is not None:
            o = reports[best_j]
            reasons.append(f"nearest prior work: report {o['id']} '{o['title'][:80]}' ({o.get('year')}), similarity {best:.2f}")
        else:
            reasons.append("no earlier work in corpus to compare against")
        claims = store.query("SELECT id, page, snippet FROM evidence WHERE report_id=? AND field='novelty_claim' LIMIT 2",
                             (r["id"],))
        for cl in claims:
            reasons.append(f"claimed novelty to verify (evidence {cl['id']}, p.{cl['page']})")
        _put(store, r["id"], -1, "novelty", 1.0 - best, reasons)

    # evidence strength from appraisal
    for r in reports:
        fr = final_ratings(store, r["study_id"])
        vals, reasons = [], []
        for a in STRENGTH_ASPECTS:
            if a not in fr:
                continue
            rt = fr[a]["rating"]
            if rt == "not_assessable":
                reasons.append(f"{a}: not assessable")
                continue
            vals.append(RATING_VALUE.get(rt, 0.0))
            reasons.append(f"{a}: {rt} ({fr[a]['source']})")
        if not vals:
            _put(store, r["id"], -1, "evidence_strength", None, ["not appraised yet"] + reasons)
        else:
            _put(store, r["id"], -1, "evidence_strength", sum(vals) / len(vals), reasons)

    # project potential
    res = proto.project_resources or {}
    own_datasets = [d.lower() for d in res.get("datasets", [])]
    for r in reports:
        sc, reasons = 0.0, []
        ev = store.query("SELECT field, value, conditions, page FROM evidence WHERE report_id=? AND status IN "
                         "('auto_verified','human_confirmed')", (r["id"],))
        metrics = [e for e in ev if e["field"] in ("f1", "precision", "recall", "accuracy", "auroc", "fpr", "asr",
                                                   "pairwise_accuracy")]
        arts = [e for e in ev if e["field"] == "artifacts"]
        if arts:
            sc += 0.3
            reasons.append(f"artefacts available (p.{arts[0]['page']})")
        if metrics:
            sc += 0.25
            reasons.append(f"{len(metrics)} reported metric values give a re-testable baseline")
        text = f"{r['title']} {r.get('abstract') or ''}".lower()
        matched_ds = [d for d in own_datasets if d in text or any(d in str(e.get("value", "")).lower() or
                                                                  d in str(e.get("conditions", "")).lower() for e in ev)]
        if matched_ds:
            sc += 0.25
            reasons.append("uses a dataset we have: " + ", ".join(matched_ds))
        fr = final_ratings(store, r["study_id"])
        weak = [a for a in ("data_leakage", "experimental_design", "baseline_selection", "generalisability")
                if fr.get(a, {}).get("rating") in ("partly", "not_met", "not_reported")]
        if weak and metrics:
            sc += 0.2
            reasons.append("testable weakness: " + ", ".join(weak))
        if not ev:
            reasons.append("no full-text evidence yet: potential based on metadata only")
        _put(store, r["id"], -1, "project_potential", min(sc, 1.0), reasons)

    store.audit("rank.all", None, None, reports=len(reports))
    return {"reports": len(reports)}


def ranked(store: Store, dimension: str = "relevance", rq_index: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
    if dimension not in DIMENSIONS:
        raise ValueError(f"dimension must be one of {DIMENSIONS}")
    rq = rq_index if dimension == "relevance" else -1
    rows = store.query(
        "SELECT r.id, r.title, r.year, r.pub_type, s.score, s.reasons FROM rank_score s JOIN report r ON r.id=s.report_id "
        "WHERE s.dimension=? AND s.rq_index=? ORDER BY s.score DESC, r.year DESC, r.id" + (f" LIMIT {int(limit)}" if limit else ""),
        (dimension, rq))
    for r in rows:
        if r["score"] == -1.0:
            r["score"] = None
    return rows


def scores_for(store: Store, report_id: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in store.query("SELECT * FROM rank_score WHERE report_id=?", (report_id,)):
        key = s["dimension"] if s["rq_index"] < 0 else f"{s['dimension']}_rq{s['rq_index'] + 1}"
        out[key] = {"score": None if s["score"] == -1.0 else s["score"], "reasons": s["reasons"]}
    return out
