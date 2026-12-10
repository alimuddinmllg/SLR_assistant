"""Research-gap cards, counter-evidence search, and the opportunity map.

A gap card must carry: a testable claim (population, condition, comparator, outcome), the
nearest studies and counter-evidence with locators, the search coverage behind it, a minimum
experiment and a closure condition, and a status. Placement on the opportunity map is
computed from evidence (gap strength, feasibility, impact) and every number has reasons.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .compare import conflicts as find_conflicts
from .compare import passport
from .db import Store
from .extract.metrics import canonical_metric
from .models import GapClaim, GapStatus
from .protocol import current_protocol
from .registry import add_dependency
from .text import BM25, tokens

USABLE = ("auto_verified", "human_confirmed")


def create_gap(store: Store, rq_index: int, claim: GapClaim, min_experiment: str, closure_condition: str,
               notes: str | None = None) -> int:
    proto = current_protocol(store)
    if not 0 <= rq_index < len(proto.research_questions):
        raise ValueError(f"rq_index must be 0..{len(proto.research_questions) - 1}")
    for name, v in (("min_experiment", min_experiment), ("closure_condition", closure_condition),
                    *claim.model_dump().items()):
        if not v or not str(v).strip():
            raise ValueError(f"gap card field '{name}' is required")
    gid = store.insert("gap_card", rq_index=rq_index, claim=claim.model_dump(), min_experiment=min_experiment,
                       closure_condition=closure_condition, status=GapStatus.CANDIDATE.value, notes=notes,
                       nearest_study_ids=[], counter_evidence=[], search_coverage={}, conflicts=[])
    store.audit("gap.create", "gap_card", gid, claim=claim.text())
    return gid


def _included_reports(store: Store) -> list[dict[str, Any]]:
    from .screening import final_decision

    out = []
    for r in store.query("SELECT * FROM report ORDER BY id"):
        ft, _ = final_decision(store, r["id"], "full_text")
        ta, _ = final_decision(store, r["id"], "title_abstract")
        if ft == "include" or (ft == "pending" and ta == "include"):
            out.append(r)
    return out


def search_coverage(store: Store) -> dict[str, Any]:
    runs = store.query("SELECT source, query_sent, executed_at, n_results, status, kind FROM search_run ORDER BY id")
    inc = _included_reports(store)
    missing_ft = [r["id"] for r in inc if not store.scalar("SELECT count(*) FROM document WHERE report_id=?", (r["id"],))]
    return {"runs": runs, "sources": sorted({r["source"] for r in runs if r["status"] == "ok"}),
            "failed_sources": sorted({r["source"] for r in runs if r["status"] == "failed"}),
            "last_search": max((r["executed_at"] for r in runs), default=None),
            "included_reports": len(inc), "full_text_missing": missing_ft}


def _claim_metric(claim: GapClaim) -> str | None:
    m, _ = canonical_metric(claim.outcome)
    return m


def _condition_tags(text: str) -> set[str]:
    t = text.lower()
    tags = set()
    if re.search(r"independent|external|cross[- ]dataset|other source|unseen|out[- ]of[- ]domain", t):
        tags.add("cross_dataset")
    if re.search(r"out[- ]of[- ]distribution|\bood\b|shift", t):
        tags.add("ood")
    if re.search(r"internal|same source|in[- ]distribution", t):
        tags.add("internal")
    return tags


def investigate(store: Store, gap_id: int, top_k: int = 5) -> dict[str, Any]:
    g = store.get("gap_card", gap_id)
    if g is None:
        raise ValueError(f"no gap card {gap_id}")
    claim = GapClaim(**g["claim"])
    reports = _included_reports(store) or store.query("SELECT * FROM report ORDER BY id")
    # nearest studies: BM25 over title + abstract + verified evidence snippets
    texts = []
    for r in reports:
        snips = " ".join(e["snippet"] or "" for e in store.query(
            f"SELECT snippet FROM evidence WHERE report_id=? AND status IN {USABLE}", (r["id"],)))
        texts.append(tokens(f"{r['title']} {r.get('abstract') or ''} {snips}"))
    q = tokens(f"{claim.population} {claim.condition} {claim.outcome} {claim.comparator}")
    bm = BM25(texts) if texts else None
    scored = sorted(((bm.score(q, i), r) for i, r in enumerate(reports)), key=lambda x: -x[0]) if bm else []
    nearest = []
    for s, r in scored[:top_k]:
        if s <= 0:
            continue
        nearest.append({"study_id": r["study_id"], "report_id": r["id"], "title": r["title"], "score": round(s, 3)})

    # counter-evidence: verified results on the claimed outcome metric under the claimed condition
    metric = _claim_metric(claim)
    want = _condition_tags(claim.condition)
    pop_terms = set(tokens(claim.population))
    cond_terms = set(tokens(claim.condition)) - pop_terms
    counter = []
    for e in store.query(f"SELECT * FROM evidence WHERE kind='metric' AND status IN {USABLE}"):
        if metric and e["field"] != metric:
            continue
        p = passport(e)
        ctx = set(tokens(" ".join(str(x) for x in (e.get("snippet"), p.dataset, p.model, e.get("col_header")) if x)))
        rep = store.get("report", e["report_id"]) if e.get("report_id") else None
        ctx |= set(tokens(f"{rep['title']} {rep.get('abstract') or ''}")) if rep else set()
        # a result only answers the gap if it was obtained under the gap's condition: the evaluation tag when the
        # condition names one, otherwise most of the condition's own terms in the result's context
        cond_ok = (p.test_independence in want) if want else (
            len(cond_terms & ctx) / len(cond_terms) >= 0.5 if cond_terms else True)
        pop_overlap = len(pop_terms & ctx) / (len(pop_terms) or 1)
        if cond_ok and pop_overlap >= 0.34:
            counter.append({"evidence_id": e["id"], "study_id": e["study_id"], "page": e["page"],
                            "value": e["value"], "unit": e["unit"], "match": "direct" if pop_overlap >= 0.6 else "partial",
                            "condition": p.test_independence, "dataset": p.dataset})
    # facts that state the condition was evaluated (e.g. independent test) count as partial counter-evidence
    for e in store.query(f"SELECT * FROM evidence WHERE kind='fact' AND field='independent_test' AND status IN {USABLE}"):
        if "cross_dataset" in want or "ood" in want:
            rep = store.get("report", e["report_id"])
            ctx = set(tokens(f"{e.get('snippet')} {rep['title'] if rep else ''} {rep.get('abstract') if rep else ''}"))
            if len(pop_terms & ctx) / (len(pop_terms) or 1) >= 0.34 and not any(
                    c["study_id"] == e["study_id"] for c in counter):
                counter.append({"evidence_id": e["id"], "study_id": e["study_id"], "page": e["page"], "value": e["value"],
                                "unit": None, "match": "partial", "condition": "stated in text", "dataset": None})

    cov = search_coverage(store)
    confl = [c for c in find_conflicts(store) if not metric or c["metric"] == metric]

    # gap strength: how weakly the question is answered after the counter-evidence search
    direct = {c["study_id"] for c in counter if c["match"] == "direct"}
    partial = {c["study_id"] for c in counter if c["match"] == "partial"} - direct
    strength = 1.0 - 0.5 * len(direct) - 0.15 * len(partial)
    s_reasons = [f"{len(direct)} studies answer it directly, {len(partial)} partially"]
    if cov["full_text_missing"]:
        strength -= 0.1
        s_reasons.append(f"{len(cov['full_text_missing'])} included reports without full text: gap may be answered there")
    if len(cov["sources"]) < 3:
        strength -= 0.1
        s_reasons.append(f"only {len(cov['sources'])} sources searched")
    if confl:
        strength += 0.1
        s_reasons.append(f"{len(confl)} conflicting result groups on this outcome")
    strength = max(0.0, min(1.0, strength))

    feas, f_reasons = feasibility(store, claim, g["min_experiment"] or "", nearest)
    impact, i_reasons = _impact(store, g["rq_index"], nearest)

    if direct:
        suggestion = GapStatus.ANSWERED.value if len(direct) >= 2 else "narrow"
    elif nearest:
        suggestion = GapStatus.SUPPORTED.value
    else:
        suggestion = GapStatus.CANDIDATE.value
    store.update("gap_card", gap_id, nearest_study_ids=nearest, counter_evidence=counter, search_coverage=cov,
                 strength=round(strength, 3), feasibility=round(feas, 3), impact=round(impact, 3), conflicts=confl,
                 needs_review=1 if (g.get("notes") or "").startswith("Suggested by") and g["status"] == "candidate" else 0)
    add_dependency(store, [c["evidence_id"] for c in counter], "gap_card", gap_id)
    store.audit("gap.investigate", "gap_card", gap_id, counter=len(counter), suggestion=suggestion)
    return {"gap_id": gap_id, "nearest": nearest, "counter_evidence": counter, "coverage": cov, "conflicts": confl,
            "strength": strength, "strength_reasons": s_reasons, "feasibility": feas, "feasibility_reasons": f_reasons,
            "impact": impact, "impact_reasons": i_reasons, "suggested_status": suggestion}


def feasibility(store: Store, claim: GapClaim, min_experiment: str, nearest: list[dict[str, Any]]) -> tuple[float, list[str]]:
    res = current_protocol(store).project_resources or {}
    score, reasons = 0.0, []
    datasets = [d.lower() for d in res.get("datasets", [])]
    blob = f"{claim.population} {claim.condition} {min_experiment}".lower()
    have = [d for d in datasets if d in blob]
    if have:
        score += 0.4
        reasons.append("dataset in hand: " + ", ".join(have))
    elif datasets:
        score += 0.15
        reasons.append("own datasets exist but none named in the claim; data collection likely needed")
    else:
        reasons.append("no project datasets recorded in protocol.project_resources")
    if not have:
        named = sorted({str(d) for n in nearest for e in store.query(
            f"SELECT conditions FROM evidence WHERE study_id=? AND kind='metric' AND status IN {USABLE}", (n["study_id"],))
            if (d := (e["conditions"] or {}).get("dataset"))})
        if named:
            score += 0.25
            reasons.append("benchmark data named by nearby studies (check it is public): " + ", ".join(named[:5]))
    gpu = res.get("gpu_gb")
    need = re.search(r"(\d+)\s?gb", min_experiment.lower())
    if gpu and need:
        if int(need.group(1)) <= float(gpu):
            score += 0.3
            reasons.append(f"compute fits: needs {need.group(1)} GB, have {gpu} GB")
        else:
            reasons.append(f"compute short: needs {need.group(1)} GB, have {gpu} GB")
    elif gpu:
        score += 0.2
        reasons.append(f"no stated compute need; {gpu} GB GPU available")
    arts = 0
    for n in nearest:
        arts += store.scalar(f"SELECT count(*) FROM evidence WHERE study_id=? AND field='artifacts' AND status IN {USABLE}",
                             (n["study_id"],)) > 0
    if arts:
        score += min(0.3, 0.15 * arts)
        reasons.append(f"{arts} nearby studies release code/data (re-testable baselines)")
    return min(1.0, score), reasons


def _impact(store: Store, rq_index: int, nearest: list[dict[str, Any]]) -> tuple[float, list[str]]:
    years: Counter[int] = Counter()
    for n in nearest:
        y = store.scalar("SELECT year FROM report WHERE id=?", (n["report_id"],))
        if y:
            years[int(y)] += 1
    reasons = [f"answers RQ{rq_index + 1}"]
    score = 0.4
    if years:
        recent = sum(c for y, c in years.items() if y >= max(years) - 1)
        if recent >= max(1, len(nearest) // 2):
            score += 0.3
            reasons.append(f"recent activity: {recent} of {len(nearest)} nearest studies in the last two years")
    cites = [store.scalar("SELECT citation_count FROM report WHERE id=?", (n["report_id"],)) or 0 for n in nearest]
    if cites and max(cites) >= 50:
        score += 0.2
        reasons.append(f"well-cited neighbourhood (max {max(cites)} citations)")
    return min(1.0, score), reasons


def set_status(store: Store, gap_id: int, status: str, reviewer: str, note: str | None = None) -> None:
    GapStatus(status)
    store.update("gap_card", gap_id, status=status, notes=note)
    store.audit("gap.status", "gap_card", gap_id, actor=reviewer, status=status, note=note)


def quadrant(strength: float | None, feasibility_: float | None, status: str) -> str:
    if status in (GapStatus.ANSWERED.value, GapStatus.REJECTED.value):
        return "skip"
    if strength is None or feasibility_ is None:
        return "not_investigated"
    if strength >= 0.5:
        return "pursue_now" if feasibility_ >= 0.5 else "partner_or_fund"
    return "quick_win" if feasibility_ >= 0.5 else "skip"


def opportunity_map(store: Store) -> list[dict[str, Any]]:
    out = []
    for g in store.query("SELECT * FROM gap_card ORDER BY id"):
        claim = GapClaim(**g["claim"])
        out.append({"gap_id": g["id"], "claim": claim.text(), "title": g.get("title"), "rq": g["rq_index"] + 1, "status": g["status"],
                    "strength": g["strength"], "feasibility": g["feasibility"], "impact": g["impact"],
                    "conflicts": len(g["conflicts"] or []), "quadrant": quadrant(g["strength"], g["feasibility"], g["status"]),
                    "needs_review": bool(g["needs_review"])})
    order = {"pursue_now": 0, "quick_win": 1, "partner_or_fund": 2, "not_investigated": 3, "skip": 4}
    out.sort(key=lambda x: (order[x["quadrant"]], -(x["impact"] or 0)))
    return out


# ------------------------------------------------------------------------------ suggested gap cards

# aspect -> (evaluation condition the field lacks, minimum experiment, closure condition)
_GAP_TEMPLATES: dict[str, tuple[str, str, str]] = {
    "generalisability": (
        "independent test data from another source, domain or time period (cross-dataset / out-of-distribution)",
        "Train on one included dataset and test on a second, independently collected one; report the drop.",
        "Two or more studies report {outcome} on independent test data with a stated split."),
    "data_leakage": (
        "a split by source document with near-duplicate and variant control",
        "Re-split one benchmark by source with near-duplicate removal and re-run the best reported method.",
        "A study reports {outcome} under a source-level, de-duplicated split."),
    "statistical_significance": (
        "repeated runs with variance and significance tests",
        "Re-run the two best methods over 5 seeds or folds and test the difference.",
        "The difference between the best methods is shown to exceed run-to-run variation."),
    "dataset_bias": (
        "data with documented class balance and labelling, results reported per class or subgroup",
        "Report per-class and per-source results for the best method on a dataset with documented labelling.",
        "Per-class or per-subgroup {outcome} is reported for the leading methods."),
    "baseline_selection": (
        "strong current baselines re-tuned under the same data and budget",
        "Re-tune the strongest recent baselines under one protocol and compare with the proposed methods.",
        "A study compares the leading methods under one tuning budget and protocol."),
    "reproducibility": (
        "released code and data, re-run by an independent team",
        "Re-run the main result of the most-cited included study from its released material.",
        "An independent reproduction confirms or refutes the reported {outcome}."),
}
WEAK = ("not_met", "not_reported", "partly")


def suggest_gaps(store: Store, min_share: float = 0.5, log: Any = lambda s: None, backend: Any = None,
                 refresh: bool = False) -> list[int]:
    """Draft gap cards from what each read paper leaves open and what the papers together do not test.

    See ``research_gaps.find_research_gaps``. ``refresh`` replaces earlier suggestions nobody has reviewed.
    """
    from .research_gaps import find_research_gaps

    return find_research_gaps(store, backend=backend, min_share=min_share, refresh=refresh, log=log)
