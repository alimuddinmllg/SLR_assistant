"""Screening: machine suggestions, human decisions, dual review, kappa, adjudication, low-rank audit.

Machine suggestions (reviewer 'auto', is_suggestion=1) never count as a decision. The final
decision per report and stage is: adjudicator if present, else agreeing humans, else
'conflict' (two humans disagree) or 'pending'.
"""

from __future__ import annotations

import random
from typing import Any

from .appraisal import cohen_kappa
from .db import Store
from .models import Decision, ScreeningStage
from .ranking import ranked


def suggest(store: Store, stage: str = ScreeningStage.TITLE_ABSTRACT.value, include_at: float = 0.5,
            exclude_below: float = 0.12) -> dict[str, int]:
    """Machine suggestions, tuned so that wrongly suggesting 'exclude' is rare.

    include  best relevance >= include_at and no exclusion-criterion flag;
    exclude  best relevance < exclude_below, the title/abstract misses every term of at least one
             concept block (it would not match the Boolean query), and an abstract was available;
    unclear  everything else, including exclusion-criterion flags on otherwise relevant records.
    Benchmarked on SYNERGY+ (`slr bench screening`).
    """
    from .protocol import current_protocol
    from .text import tokens

    ScreeningStage(stage)
    counts = {"include": 0, "exclude": 0, "unclear": 0}
    try:
        blocks = [set(tokens(" ".join(b))) for b in current_protocol(store).search_terms]
    except Exception:  # no protocol yet
        blocks = []
    blocks = [b for b in blocks if b]
    reports = store.query("SELECT id, title, abstract FROM report")
    for r in reports:
        rel = store.query("SELECT score, reasons FROM rank_score WHERE report_id=? AND dimension='relevance'", (r["id"],))
        if not rel:
            continue
        best = max(x["score"] for x in rel)
        reasons = [s for x in rel for s in (x["reasons"] or [])]
        excl = [s for s in reasons if s.startswith("may meet exclusion")]
        doc = set(tokens(f"{r['title']} {r.get('abstract') or ''}"))
        missed = [i for i, b in enumerate(blocks) if not (b & doc)]
        if best >= include_at and not excl:
            d, why = Decision.INCLUDE, f"relevance {best:.2f}"
        elif best < exclude_below and r.get("abstract") and (missed or not blocks):
            d, why = Decision.EXCLUDE, f"relevance {best:.2f} below {exclude_below}" + (
                f"; no term of concept block {missed[0] + 1}" if missed else "")
        else:
            d, why = Decision.UNCLEAR, f"relevance {best:.2f}" + (f"; {excl[0]}" if excl else "")
        store.execute("DELETE FROM screening WHERE report_id=? AND stage=? AND reviewer='auto'", (r["id"], stage))
        store.insert("screening", report_id=r["id"], stage=stage, reviewer="auto", decision=d.value, reason=why,
                     is_suggestion=1)
        counts[d.value] += 1
    store.audit("screening.suggest", None, None, stage=stage, **counts)  # type: ignore[arg-type]
    return counts


def decide(store: Store, report_id: int, decision: str, reviewer: str, reason: str | None = None,
           stage: str = ScreeningStage.TITLE_ABSTRACT.value) -> int:
    Decision(decision)
    ScreeningStage(stage)
    if reviewer == "auto":
        raise ValueError("'auto' is reserved for machine suggestions")
    if store.get("report", report_id) is None:
        raise ValueError(f"no report {report_id}")
    if decision == Decision.EXCLUDE.value and stage == ScreeningStage.FULL_TEXT.value and not reason:
        raise ValueError("full-text exclusions need a reason (PRISMA 2020 item 16b)")
    store.execute("DELETE FROM screening WHERE report_id=? AND stage=? AND reviewer=?", (report_id, stage, reviewer))
    sid = store.insert("screening", report_id=report_id, stage=stage, reviewer=reviewer, decision=decision, reason=reason)
    store.audit("screening.decide", "report", report_id, actor=reviewer, stage=stage, decision=decision, reason=reason)
    return sid


def final_decision(store: Store, report_id: int, stage: str) -> tuple[str, str | None]:
    rows = store.query("SELECT * FROM screening WHERE report_id=? AND stage=? AND is_suggestion=0 ORDER BY id",
                       (report_id, stage))
    adj = [r for r in rows if r["reviewer"].startswith("adjudicator")]
    if adj:
        return adj[-1]["decision"], adj[-1]["reason"]
    if not rows:
        return "pending", None
    ds = {r["decision"] for r in rows}
    if len(ds) == 1:
        return rows[-1]["decision"], rows[-1]["reason"]
    return "conflict", "; ".join(f"{r['reviewer']}: {r['decision']}" for r in rows)


def stage_summary(store: Store, stage: str) -> dict[str, Any]:
    out: dict[str, Any] = {"include": [], "exclude": [], "unclear": [], "conflict": [], "pending": []}
    reasons: dict[str, int] = {}
    for r in store.query("SELECT id FROM report ORDER BY id"):
        d, why = final_decision(store, r["id"], stage)
        out[d].append(r["id"])
        if d == "exclude":
            reasons[why or "no reason given"] = reasons.get(why or "no reason given", 0) + 1
    out["exclusion_reasons"] = reasons
    return out


def screening_kappa(store: Store, r1: str, r2: str, stage: str) -> dict[str, Any]:
    rows = store.query("SELECT a.report_id, a.decision AS d1, b.decision AS d2 FROM screening a JOIN screening b ON "
                       "a.report_id=b.report_id AND a.stage=b.stage WHERE a.reviewer=? AND b.reviewer=? AND a.stage=?",
                       (r1, r2, stage))
    return {"n": len(rows), "kappa": cohen_kappa([r["d1"] for r in rows], [r["d2"] for r in rows]),
            "conflicts": [r["report_id"] for r in rows if r["d1"] != r["d2"]]}


def best_kappa(store: Store, stage: str) -> dict[str, Any] | None:
    reviewers = [r["reviewer"] for r in store.query(
        "SELECT reviewer, count(*) n FROM screening WHERE stage=? AND is_suggestion=0 AND reviewer NOT LIKE 'adjudicator%' "
        "GROUP BY reviewer ORDER BY n DESC", (stage,))]
    if len(reviewers) < 2:
        return None
    k = screening_kappa(store, reviewers[0], reviewers[1], stage)
    k["reviewers"] = reviewers[:2]
    return k


def low_rank_audit_sample(store: Store, k: int = 10, rq_index: int = 0, seed: int = 13) -> list[int]:
    """Random sample from the bottom half of the relevance ranking that no human has screened yet."""
    rows = ranked(store, "relevance", rq_index)
    bottom = rows[len(rows) // 2:]
    unscreened = [r["id"] for r in bottom if store.scalar(
        "SELECT count(*) FROM screening WHERE report_id=? AND is_suggestion=0", (r["id"],)) == 0]
    rng = random.Random(seed)
    sample = rng.sample(unscreened, min(k, len(unscreened)))
    store.audit("screening.audit_sample", None, None, sample=sample)
    return sample


def suggestion_recall(store: Store, stage: str = ScreeningStage.TITLE_ABSTRACT.value) -> dict[str, Any]:
    """Recall of machine suggestions against human final includes; lists eligible papers wrongly excluded."""
    tp = fn = 0
    missed = []
    for r in store.query("SELECT id FROM report"):
        human, _ = final_decision(store, r["id"], stage)
        if human != "include":
            continue
        sug = store.scalar("SELECT decision FROM screening WHERE report_id=? AND stage=? AND reviewer='auto'",
                           (r["id"], stage))
        if sug == "exclude":
            fn += 1
            missed.append(r["id"])
        else:
            tp += 1
    return {"recall": (tp / (tp + fn)) if (tp + fn) else None, "eligible": tp + fn, "wrongly_excluded": missed}
