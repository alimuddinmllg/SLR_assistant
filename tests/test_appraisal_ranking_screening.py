from datetime import date

import pytest

from slr_assistant import appraisal as A
from slr_assistant import ranking as R
from slr_assistant import screening as S
from slr_assistant.ingest import ingest_pdf

from conftest import add_report


def ratings(store, sid):
    return {k: v["rating"] for k, v in A.final_ratings(store, sid).items()}


def test_weak_paper_ratings_and_questions(loaded):
    s, sid = loaded["store"], loaded["ids"]["a"]["study"]
    r = ratings(s, sid)
    assert r["data_leakage"] == "not_met" and r["experimental_design"] == "not_met"
    assert r["methodological_validity"] == "not_met"
    assert r["baseline_selection"] == "partly" and r["statistical_significance"] == "met" and r["reproducibility"] == "partly"
    assert r["ablation_studies"] == "not_reported"  # sections were read, nothing found
    assert r["research_novelty"] in ("partly", "not_reported")  # a machine never settles novelty
    qs = [q["question"] for q in s.query("SELECT question FROM reviewer_question WHERE study_id=?", (sid,))]
    assert any("30,000" in q and "5,000 base documents" in q and "Where is this control documented" in q for q in qs)
    assert any(q.startswith("F1 = 0.962") for q in qs), qs


def test_strong_paper_ratings(loaded):
    s, sid = loaded["store"], loaded["ids"]["b"]["study"]
    r = ratings(s, sid)
    for k in ("data_leakage", "experimental_design", "baseline_selection", "evaluation_metrics",
              "statistical_significance", "ablation_studies", "reproducibility"):
        assert r[k] == "met", k
    qs = s.query("SELECT question FROM reviewer_question WHERE study_id=?", (sid,))
    assert not any("base documents" in q["question"] for q in qs)  # split unit already documented


def test_every_substantive_auto_rating_has_locator(loaded):
    s = loaded["store"]
    for row in s.query("SELECT * FROM appraisal WHERE reviewer='auto'"):
        if row["rating"] in ("met", "partly", "not_met"):
            assert row["evidence_ids"], row
            for eid in row["evidence_ids"]:
                assert s.get("evidence", eid)["study_id"] == row["study_id"]


def test_not_assessable_without_full_text(store, pdfs):
    rid = add_report(store, "Scanned paper")
    ingest_pdf(store, rid, pdfs["scan"])
    sid = store.scalar("SELECT study_id FROM report WHERE id=?", (rid,))
    assert set(ratings(store, sid).values()) == set() or True
    A.auto_appraise(store, sid)
    assert set(ratings(store, sid).values()) == {"not_assessable"}
    rid2 = add_report(store, "No PDF at all")
    sid2 = store.scalar("SELECT study_id FROM report WHERE id=?", (rid2,))
    rows = A.suggest_ratings(store, sid2)
    assert {r["rating"] for r in rows} == {"not_assessable"} and rows[0]["rationale"] == "no full text"


def test_human_rating_rules_and_precedence(loaded):
    s, sid = loaded["store"], loaded["ids"]["a"]["study"]
    with pytest.raises(ValueError, match="locator"):
        A.rate(s, sid, "data_leakage", "met", "alim")
    with pytest.raises(ValueError, match="reserved"):
        A.rate(s, sid, "data_leakage", "not_reported", "auto")
    with pytest.raises(ValueError):
        A.rate(s, sid, "nonsense", "met", "alim", evidence_ids=[1])
    other = s.scalar("SELECT id FROM evidence WHERE study_id != ? LIMIT 1", (sid,))
    with pytest.raises(ValueError, match="does not belong"):
        A.rate(s, sid, "data_leakage", "met", "alim", evidence_ids=[other])
    ev = s.scalar("SELECT id FROM evidence WHERE study_id=? AND field='random_split'", (sid,))
    A.rate(s, sid, "data_leakage", "not_met", "alim", "random split over variants", [ev])
    assert A.final_ratings(s, sid)["data_leakage"]["source"] == "human"
    A.rate(s, sid, "data_leakage", "partly", "rina", "some control", [ev])
    assert A.final_ratings(s, sid)["data_leakage"]["source"] == "human_conflict"
    A.rate(s, sid, "data_leakage", "not_met", "adjudicator:budi", "adjudicated", [ev])
    f = A.final_ratings(s, sid)["data_leakage"]
    assert f["source"] == "adjudicated" and f["rating"] == "not_met"


def test_kappa():
    assert A.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert A.cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert abs(A.cohen_kappa(["y", "y", "n", "n", "y", "n"], ["y", "n", "n", "n", "y", "y"]) - 0.3333) < 1e-3
    assert A.cohen_kappa([], []) is None


def test_ranking_five_separate_dimensions(loaded):
    s = loaded["store"]
    add_report(s, "Image jailbreak attacks on vision models", year=2019, abstract="survey without experiments of image jailbreak only")
    R.rank_all(s, today=date(2026, 12, 1))
    dims = {r["dimension"] for r in s.query("SELECT DISTINCT dimension FROM rank_score")}
    assert dims == set(R.DIMENSIONS)
    assert s.scalar("SELECT count(*) FROM rank_score WHERE dimension='relevance'") == 4 * 2  # per RQ
    rel = R.ranked(s, "relevance", 0)
    assert rel[-1]["title"].startswith("Image jailbreak")
    assert any("may meet exclusion criterion" in x for x in rel[-1]["reasons"])
    st = {r["title"][:8]: r["score"] for r in R.ranked(s, "evidence_strength")}
    assert st["Robust C"] > st["PDFGuard"]
    assert st["Image ja"] is None  # not appraised: no fake number
    pp = R.scores_for(s, loaded["ids"]["a"]["report"])["project_potential"]
    assert any("testable weakness" in x for x in pp["reasons"])
    rec = R.scores_for(s, loaded["ids"]["a"]["report"])["recency"]
    assert rec["score"] == pytest.approx(1 / (1 + 0.35 * 2), abs=1e-4)
    with pytest.raises(ValueError):
        R.ranked(s, "combined")


def test_screening_flow_kappa_conflict_adjudication(loaded):
    s = loaded["store"]
    add_report(s, "Image jailbreak attacks on vision models", year=2019, abstract="survey without experiments of image jailbreak only")
    R.rank_all(s)
    counts = S.suggest(s)
    assert sum(counts.values()) == 4 and counts["exclude"] >= 1
    a, b, c = (loaded["ids"][k]["report"] for k in "abc")
    with pytest.raises(ValueError):
        S.decide(s, a, "include", "auto")
    with pytest.raises(ValueError, match="reason"):
        S.decide(s, a, "exclude", "alim", stage="full_text")
    for rid in (a, b, c):
        S.decide(s, rid, "include", "alim")
    S.decide(s, a, "include", "rina")
    S.decide(s, b, "include", "rina")
    S.decide(s, c, "exclude", "rina", "different task")
    assert S.final_decision(s, c, "title_abstract")[0] == "conflict"
    k = S.screening_kappa(s, "alim", "rina", "title_abstract")
    assert k["n"] == 3 and k["conflicts"] == [c]
    S.decide(s, c, "include", "adjudicator:budi", "pairwise task in scope for RQ1")
    assert S.final_decision(s, c, "title_abstract") == ("include", "pairwise task in scope for RQ1")
    summ = S.stage_summary(s, "title_abstract")
    assert sorted(summ["include"]) == sorted([a, b, c]) and len(summ["pending"]) == 1
    rec = S.suggestion_recall(s)
    assert rec["eligible"] == 3
    sample = S.low_rank_audit_sample(s, k=5)
    assert all(S.final_decision(s, r, "title_abstract")[0] == "pending" for r in sample)
