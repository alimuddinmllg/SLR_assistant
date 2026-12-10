"""12-aspect appraisal with locators, Not reported vs Not assessable, reviewer questions, dual-rating kappa.

Auto ratings are suggestions by reviewer "auto"; a human rating for the same aspect wins
in every export. A rating without supporting evidence ids is only allowed for
Not reported / Not assessable.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .db import Store
from .models import (
    APPRAISAL_ASPECTS,
    ASPECT_FACTS,
    ASPECT_KEYS,
    CRITICAL_QUESTIONS,
    JUDGEMENT_ASPECTS,
    Rating,
)

USABLE = ("auto_verified", "human_confirmed")


def _facts(store: Store, study_id: int) -> dict[str, list[dict[str, Any]]]:
    rows = store.query(f"SELECT * FROM evidence WHERE study_id=? AND status IN {USABLE} ORDER BY id", (study_id,))
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["field"], []).append(r)
    return out


def _sections_read(store: Store, study_id: int) -> tuple[set[str], bool]:
    """Sections parsed with text across the study's documents, and whether any full text exists."""
    docs = store.query("SELECT d.id FROM document d JOIN report r ON r.id=d.report_id WHERE r.study_id=?", (study_id,))
    names: set[str] = set()
    for d in docs:
        for s in store.query("SELECT name, length(text) AS n FROM section WHERE document_id=?", (d["id"],)):
            if (s["n"] or 0) >= 10:
                names.add(s["name"])
    return names, bool(docs)


def _ids(*groups: list[dict[str, Any]] | None) -> list[int]:
    return [e["id"] for g in groups if g for e in g][:8]


def _pos(rows: list[dict[str, Any]] | None, polarity: str = "positive") -> list[dict[str, Any]]:
    return [r for r in rows or [] if (r.get("conditions") or {}).get("polarity", "positive") == polarity]


def _fact_checks(store: Store, study_id: int, f: dict[str, list[dict[str, Any]]],
                 metrics: list[dict[str, Any]]) -> dict[str, tuple[Rating, str, list[int]]]:
    """What the text shows for each extracted fact: (rating, reason, evidence ids). Missing key: nothing found."""
    c: dict[str, tuple[Rating, str, list[int]]] = {}
    if f.get("claim_scope") or f.get("novelty_claim"):
        c["claim_scope"] = (Rating.MET, "contribution statement located", _ids(f.get("claim_scope"), f.get("novelty_claim")))
    if f.get("related_work"):
        c["related_work"] = (Rating.MET, "related-work discussion located", _ids(f.get("related_work")))
    if f.get("data_provenance"):
        c["data_provenance"] = (Rating.MET, "source/version of data described", _ids(f.get("data_provenance")))
    elif f.get("dataset_size"):
        c["data_provenance"] = (Rating.PARTLY, "dataset size given, provenance/version not found",
                                _ids(f.get("dataset_size")))
    if f.get("dataset_bias"):
        c["dataset_bias"] = (Rating.MET, "class balance, labelling or bias discussed", _ids(f.get("dataset_bias")))
    if f.get("split_unit"):
        c["split_unit"] = (Rating.MET, "split unit stated", _ids(f.get("split_unit")))
    elif f.get("split_ratio") or f.get("random_split"):
        why = "split described without the unit it was made on"
        if f.get("derived_variants"):
            why += "; data contains derived variants, so a variant-level split risks leakage"
        c["split_unit"] = (Rating.PARTLY, why, _ids(f.get("split_ratio"), f.get("random_split"), f.get("derived_variants")))
    if f.get("leakage"):
        c["leakage"] = (Rating.MET, "leakage / duplicate control described", _ids(f.get("leakage")))
    elif f.get("derived_variants") and f.get("random_split"):
        c["leakage"] = (Rating.NOT_MET, "random split over derived variants with no leakage control found",
                        _ids(f.get("derived_variants"), f.get("random_split")))
    if f.get("independent_test"):
        c["independent_test"] = (Rating.MET, "evaluation on independent/external data", _ids(f.get("independent_test")))
    elif any((m.get("conditions") or {}).get("test_independence") == "internal" for m in metrics):
        c["independent_test"] = (Rating.NOT_MET, "only internal test results found", [
            m["id"] for m in metrics if (m.get("conditions") or {}).get("test_independence") == "internal"][:4])
    if f.get("baseline_fairness"):
        c["baseline_fairness"] = (Rating.MET, "baselines tuned under the same protocol", _ids(f.get("baseline_fairness")))
    elif f.get("baselines_present"):
        c["baseline_fairness"] = (Rating.PARTLY, "baselines compared; equal tuning budget not stated",
                                  _ids(f.get("baselines_present")))
    if f.get("metric_threshold"):
        c["metric_threshold"] = (Rating.MET, "metric definition / threshold reported", _ids(f.get("metric_threshold")))
    elif metrics:
        c["metric_threshold"] = (Rating.PARTLY, "metrics reported without definition or threshold",
                                 [m["id"] for m in metrics][:3])
    unc_metrics = [m for m in metrics if (m.get("conditions") or {}).get("uncertainty") is not None]
    if f.get("uncertainty") or unc_metrics:
        c["uncertainty"] = (Rating.MET, "variance / intervals / significance reported",
                            _ids(f.get("uncertainty")) + [m["id"] for m in unc_metrics][:3])
    if f.get("ablations"):
        c["ablations"] = (Rating.MET, "ablation reported", _ids(f.get("ablations")))
    if f.get("robustness"):
        c["robustness"] = (Rating.MET, "robustness / shift evaluated", _ids(f.get("robustness")))
    if f.get("artifacts"):
        c["artifacts"] = (Rating.MET, "public artefact link or release statement", _ids(f.get("artifacts")))
    elif f.get("artifacts_promised"):
        c["artifacts"] = (Rating.PARTLY, "release promised or on request only", _ids(f.get("artifacts_promised")))
    if f.get("generalisability"):
        c["generalisability"] = (Rating.MET, "limitations stated", _ids(f.get("generalisability")))
    return c


def _combine(found: list[tuple[Rating, str, list[int]]], n_facts: int) -> tuple[Rating, str, list[int]]:
    """One aspect from its facts: any not met -> not met; all facts met -> met; anything found -> partly."""
    ev = [i for _, _, ids in found for i in ids][:8]
    why = "; ".join(w for _, w, _ in found)
    if any(r == Rating.NOT_MET for r, _, _ in found):
        return Rating.NOT_MET, why, ev
    if len(found) == n_facts and all(r == Rating.MET for r, _, _ in found):
        return Rating.MET, why, ev
    return Rating.PARTLY, why, ev


def suggest_ratings(store: Store, study_id: int) -> list[dict[str, Any]]:
    f = _facts(store, study_id)
    read, has_text = _sections_read(store, study_id)
    metrics = [e for e in store.query(f"SELECT * FROM evidence WHERE study_id=? AND kind='metric' AND status IN {USABLE}",
                                      (study_id,))]
    checks = _fact_checks(store, study_id, f, metrics)
    if "related_work" in read and "related_work" not in checks:
        checks["related_work"] = (Rating.PARTLY, "related-work section present; coverage not assessed", [])
    out = []
    for key, title, where, _q in APPRAISAL_ASPECTS:
        facts = [fact if fact != "novelty_claim" else "claim_scope" for fact in ASPECT_FACTS[key]]
        facts = list(dict.fromkeys(facts))
        found = [checks[x] for x in facts if x in checks]
        rating: Rating | None = None
        why: str = ""
        ev: list[int] = []
        if found:
            rating, why, ev = _combine(found, len(facts))
            if key in JUDGEMENT_ASPECTS and rating == Rating.MET:
                rating, why = Rating.PARTLY, why + "; needs a reviewer's judgement"
            if rating in (Rating.MET, Rating.PARTLY, Rating.NOT_MET) and not ev:
                rating = None  # a substantive rating needs a locator
        if rating is None:
            relevant_read = has_text and any(s in read for s in where)
            if relevant_read:
                rating, why = Rating.NOT_REPORTED, f"read {', '.join(s for s in where if s in read)}; not stated"
            else:
                rating = Rating.NOT_ASSESSABLE
                why = "no full text" if not has_text else f"sections not parsed: {', '.join(where)}"
        out.append({"aspect": key, "title": title, "rating": rating.value, "rationale": why, "evidence_ids": ev})
    return out


def auto_appraise(store: Store, study_id: int) -> list[dict[str, Any]]:
    rows = suggest_ratings(store, study_id)
    for r in rows:
        store.execute(
            "INSERT INTO appraisal(study_id,aspect,rating,rationale,evidence_ids,reviewer,created_at) "
            "VALUES (?,?,?,?,?,?,datetime('now')) ON CONFLICT(study_id,aspect,reviewer) DO UPDATE SET "
            "rating=excluded.rating, rationale=excluded.rationale, evidence_ids=excluded.evidence_ids",
            (study_id, r["aspect"], r["rating"], r["rationale"], r["evidence_ids"], "auto"))
    generate_questions(store, study_id)
    store.audit("appraisal.auto", "study", study_id)
    return rows


def rate(store: Store, study_id: int, aspect: str, rating: str, reviewer: str, rationale: str = "",
         evidence_ids: list[int] | None = None) -> None:
    if aspect not in ASPECT_KEYS:
        raise ValueError(f"unknown aspect {aspect!r}; one of {ASPECT_KEYS}")
    Rating(rating)
    if reviewer == "auto":
        raise ValueError("reviewer name 'auto' is reserved for machine suggestions")
    if rating in (Rating.MET.value, Rating.PARTLY.value, Rating.NOT_MET.value) and not evidence_ids:
        raise ValueError("a substantive rating needs at least one evidence id as its locator")
    for eid in evidence_ids or []:
        e = store.get("evidence", eid)
        if e is None or e["study_id"] != study_id:
            raise ValueError(f"evidence {eid} does not belong to study {study_id}")
    store.execute(
        "INSERT INTO appraisal(study_id,aspect,rating,rationale,evidence_ids,reviewer,created_at) "
        "VALUES (?,?,?,?,?,?,datetime('now')) ON CONFLICT(study_id,aspect,reviewer) DO UPDATE SET "
        "rating=excluded.rating, rationale=excluded.rationale, evidence_ids=excluded.evidence_ids",
        (study_id, aspect, rating, rationale, evidence_ids or [], reviewer))
    store.audit("appraisal.rate", "study", study_id, actor=reviewer, aspect=aspect, rating=rating)


def final_ratings(store: Store, study_id: int) -> dict[str, dict[str, Any]]:
    """Per aspect: adjudicated rating if present, else the human rating(s), else auto."""
    rows = store.query("SELECT * FROM appraisal WHERE study_id=? ORDER BY id", (study_id,))
    out: dict[str, dict[str, Any]] = {}
    for key in ASPECT_KEYS:
        mine = [r for r in rows if r["aspect"] == key]
        adj = [r for r in mine if r["reviewer"].startswith("adjudicator")]
        human = [r for r in mine if r["reviewer"] != "auto" and not r["reviewer"].startswith("adjudicator")]
        auto = [r for r in mine if r["reviewer"] == "auto"]
        if adj:
            out[key] = {**adj[-1], "source": "adjudicated"}
        elif human:
            ratings = {r["rating"] for r in human}
            if len(ratings) == 1:
                out[key] = {**human[-1], "source": "human" if len(human) == 1 else "human_agreed"}
            else:
                out[key] = {**human[-1], "source": "human_conflict"}
        elif auto:
            out[key] = {**auto[-1], "source": "auto"}
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def appraisal_kappa(store: Store, r1: str, r2: str) -> dict[str, Any]:
    rows = store.query("SELECT a.study_id, a.aspect, a.rating AS r1, b.rating AS r2 FROM appraisal a JOIN appraisal b "
                       "ON a.study_id=b.study_id AND a.aspect=b.aspect WHERE a.reviewer=? AND b.reviewer=?", (r1, r2))
    k = cohen_kappa([r["r1"] for r in rows], [r["r2"] for r in rows])
    return {"n": len(rows), "kappa": k, "disagreements": [r for r in rows if r["r1"] != r["r2"]]}


# ---------------------------------------------------------------------------- reviewer questions

def _fmt(n: Any) -> str:
    try:
        v = float(n)
    except (TypeError, ValueError):
        return str(n)
    return f"{int(v):,}" if v.is_integer() else f"{v:g}"


def generate_questions(store: Store, study_id: int) -> list[str]:
    """Questions specific to the paper being read (design summary §3)."""
    f = _facts(store, study_id)
    ratings = {r["aspect"]: r for r in store.query("SELECT * FROM appraisal WHERE study_id=? AND reviewer='auto'",
                                                    (study_id,))}
    qs: list[tuple[str, str, list[int]]] = []
    split_settled = bool(f.get("split_unit"))
    for v in ([] if split_settled else f.get("derived_variants", [])):
        c = v.get("conditions") or {}
        nb, nv = c.get("n_base"), c.get("n_variants")
        loc = f"p.{v['page']}" if v.get("page") else "the data section"
        if nb and nv:
            q = (f"The study reports {_fmt(nv)} items derived from {_fmt(nb)} base documents ({loc}). Was the train/test "
                 f"split made on the {_fmt(nb)} base documents or on the {_fmt(nv)} variants? Where is this control "
                 f"documented?")
        else:
            q = (f"The data includes derived variants ({loc}). Was the split made on the source documents so that "
                 f"variants of one source never appear in both train and test?")
        qs.append(("data_leakage", q, [v["id"]]))
    metrics = store.query(f"SELECT * FROM evidence WHERE study_id=? AND kind='metric' AND status IN {USABLE}", (study_id,))
    cls = [m for m in metrics if (m.get("conditions") or {}).get("task") != "pairwise_ranking"]
    cls.sort(key=lambda m: (m["field"] != "f1", "ours" not in str((m.get("conditions") or {}).get("model", "")).lower()))
    if ratings.get("evaluation_metrics", {}).get("rating") in ("partly", "not_reported") and cls:
        m = cls[0]
        where = f"table on p.{m['page']}" if m.get("table_id") else f"p.{m['page']}"
        qs.append(("evaluation_metrics", f"{m['field'].upper()} = {m['value']} ({where}): which decision threshold and "
                   f"averaging were used, and was the threshold chosen on validation data rather than the test set?",
                   [m["id"]]))
    if ratings.get("baseline_selection", {}).get("rating") == "partly":
        b = f.get("baselines_present", [{}])[0]
        qs.append(("baseline_selection", f"Baselines are compared (p.{b.get('page')}). Were they re-tuned with the same "
                   "data, budget and protocol as the proposed method, or are their numbers copied from prior papers?",
                   [b["id"]] if b.get("id") else []))
    if ratings.get("generalisability", {}).get("rating") in ("not_met", "not_reported", "partly") and not f.get("independent_test"):
        qs.append(("generalisability", "All reported results appear to come from the same data source. Is there any "
                   "evaluation on documents from an independent source, and how large is the drop?", []))
    tasks = {str(t) for m in metrics if (t := (m.get("conditions") or {}).get("task"))}
    if len(tasks) > 1:
        qs.append(("evaluation_metrics", f"The paper reports results for different tasks ({', '.join(sorted(tasks))}). "
                   "Which numbers are classification scores and which are pair-ordering success, and are they ever "
                   "compared directly?", [m["id"] for m in metrics][:3]))
    if ratings.get("statistical_significance", {}).get("rating") == "not_reported" and metrics:
        qs.append(("statistical_significance", "No variance, seeds or intervals were found. Are the reported differences larger than "
                   "run-to-run variation?", []))
    nov = store.one("SELECT rs.reasons FROM rank_score rs JOIN report r ON r.id=rs.report_id WHERE r.study_id=? "
                    "AND rs.dimension='novelty' ORDER BY r.id LIMIT 1", (study_id,))
    near = next((x for x in (nov or {}).get("reasons") or [] if str(x).startswith("nearest prior work")), None)
    if near:
        qs.append(("research_novelty", f"Closest earlier paper among this review's records — {near[len('nearest prior work: '):]}. "
                   "What does this study add beyond it, and does it cite it?", []))
    if not f.get("related_work"):
        qs.append(("literature_review", "No related-work discussion was found in the parsed text. Which prior approaches "
                   "does the paper compare itself with, and are recent ones missing?", []))
    if f.get("dataset_size") and not f.get("dataset_bias"):
        d = f["dataset_size"][0]
        qs.append(("dataset_bias", f"The dataset size is given (p.{d.get('page')}) but class balance and labelling are "
                   "not discussed. What is the class ratio, and how were labels produced and checked?", [d["id"]]))
    for aspect, q, ev in qs:
        store.execute("INSERT OR IGNORE INTO reviewer_question(study_id,aspect,question,evidence_ids,created_at) "
                      "VALUES (?,?,?,?,datetime('now'))", (study_id, aspect, q, ev))
    return [q for _, q, _ in qs]


def critical_questions(store: Store, study_id: int | None = None) -> list[dict[str, Any]]:
    """Per aspect: the standing questions a human reviewer should investigate independently, plus (for a study)
    the questions raised by what was or was not found in that paper, and the current rating."""
    specific: dict[str, list[dict[str, Any]]] = {}
    ratings: dict[str, dict[str, Any]] = {}
    if study_id is not None:
        for q in store.query("SELECT * FROM reviewer_question WHERE study_id=? ORDER BY id", (study_id,)):
            specific.setdefault(q["aspect"], []).append(q)
        ratings = final_ratings(store, study_id)
    out = []
    for key, title, _where, guide in APPRAISAL_ASPECTS:
        r = ratings.get(key) or {}
        out.append({"aspect": key, "title": title, "guide": guide, "questions": list(CRITICAL_QUESTIONS[key]),
                    "paper_questions": specific.get(key, []), "rating": r.get("rating"), "source": r.get("source"),
                    "rationale": r.get("rationale"), "evidence_ids": r.get("evidence_ids") or []})
    return out
