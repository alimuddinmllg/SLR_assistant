"""The 12-aspect checklist, critical questions, gap suggestions, open-access fetching and the Findings pages."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import httpx
import respx
from fastapi.testclient import TestClient

from slr_assistant import appraisal as A
from slr_assistant import gaps as G
from slr_assistant.db import Store
from slr_assistant.fetch import candidates, fetch_and_read
from slr_assistant.models import APPRAISAL_ASPECTS, CRITICAL_QUESTIONS
from slr_assistant.search.http import PoliteClient
from slr_assistant.web.app import create_app

from conftest import add_report

USER_LIST = ["Research novelty", "Literature review", "Methodological validity", "Data leakage", "Dataset bias",
             "Baseline selection", "Experimental design", "Ablation studies", "Statistical significance",
             "Reproducibility", "Evaluation metrics", "Generalisability"]


def test_checklist_is_the_review_teams_list():
    assert [a[1] for a in APPRAISAL_ASPECTS] == USER_LIST
    assert all(len(CRITICAL_QUESTIONS[a[0]]) >= 3 for a in APPRAISAL_ASPECTS)


def test_critical_questions_per_paper(loaded):
    s, sid = loaded["store"], loaded["ids"]["a"]["study"]
    cq = A.critical_questions(s, sid)
    assert [c["title"] for c in cq] == USER_LIST
    leak = next(c for c in cq if c["aspect"] == "data_leakage")
    assert leak["rating"] == "not_met" and leak["evidence_ids"]
    assert any("base documents" in q["question"] for q in leak["paper_questions"])
    assert next(c for c in cq if c["aspect"] == "research_novelty")["rating"] != "met"  # never settled by a machine
    standing = A.critical_questions(s)
    assert standing[0]["rating"] is None and standing[0]["questions"]


def test_old_aspect_keys_migrate(tmp_path: Path):
    p = tmp_path / "old.slr.sqlite"
    s = Store(p)
    s.init_project("old")
    sid = s.insert("study", label="x")
    for aspect, reviewer in (("leakage", "alim"), ("split_unit", "auto"), ("artifacts", "rina")):
        s.execute("INSERT INTO appraisal(study_id,aspect,rating,rationale,evidence_ids,reviewer,created_at) "
                  "VALUES (?,?,?,?,?,?,datetime('now'))", (sid, aspect, "not_reported", "", "[]", reviewer))
    s.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
    s.close()
    s = Store(p)
    rows = {(r["aspect"], r["reviewer"]) for r in s.query("SELECT aspect, reviewer FROM appraisal")}
    assert rows == {("data_leakage", "alim"), ("reproducibility", "rina")}  # machine rating dropped, humans moved
    assert s.scalar("SELECT value FROM meta WHERE key='schema_version'") == "2"
    s.close()
    assert sqlite3.connect(p).execute("SELECT count(*) FROM audit_log WHERE action='migrate.aspects_v2'").fetchone()[0] == 1


def test_suggest_gaps(loaded):
    s = loaded["store"]
    made = G.suggest_gaps(s)
    assert made
    gaps = s.query("SELECT * FROM gap_card")
    assert all(g["needs_review"] == 1 and g["strength"] is not None and "Suggested by" in g["notes"] for g in gaps)
    assert G.suggest_gaps(s) == []  # same claims are not proposed twice
    assert {o["gap_id"] for o in G.opportunity_map(s)} == set(made)


def test_suggest_gaps_needs_full_texts(store):
    add_report(store, "Some paper", abstract="x")
    assert G.suggest_gaps(store) == []


@respx.mock
def test_fetch_open_access(store, pdfs):
    rid = add_report(store, "PDFGuard: Detecting Prompt Injection in PDF Documents", arxiv_id="2401.00001",
                     abstract="prompt injection detection in PDF documents")
    bad = add_report(store, "Closed paper", pdf_url="https://example.org/x.pdf", abstract="y")
    add_report(store, "No link at all", abstract="z")
    assert {r["id"] for r in candidates(store)} == {rid, bad}
    respx.get("https://arxiv.org/pdf/2401.00001").mock(return_value=httpx.Response(200, content=pdfs["a"].read_bytes()))
    respx.get("https://example.org/x.pdf").mock(return_value=httpx.Response(200, text="<html>login</html>"))
    res = fetch_and_read(store, store.path + "_pdfs", PoliteClient(sleep=lambda x: None, min_interval={}))
    assert [r["report_id"] for r in res["read"]] == [rid] and res["failed"][0]["report_id"] == bad
    sid = store.scalar("SELECT study_id FROM report WHERE id=?", (rid,))
    assert len(A.final_ratings(store, sid)) == 12
    assert [r["id"] for r in candidates(store)] == [bad]  # the one read is not fetched again


def _web(loaded) -> tuple[TestClient, str]:
    s = loaded["store"]
    p = Path(s.path)
    name = "rev"
    s.close()
    p.rename(p.with_name(f"{name}.slr.sqlite"))
    app = create_app(p.parent, client_factory=lambda: PoliteClient(sleep=lambda x: None), backend_factory=lambda: None,
                     run_jobs_inline=True)
    return TestClient(app), name


def test_findings_study_and_report_pages(loaded):
    sid = loaded["ids"]["a"]["study"]
    c, name = _web(loaded)
    r = c.get(f"/r/{name}/findings")
    assert r.status_code == 200 and "Data leakage" in r.text and "No gap cards yet" in r.text
    assert f'href="/r/{name}/study/{sid}"' in r.text
    r = c.post(f"/r/{name}/gaps/suggest", follow_redirects=True)
    assert r.status_code == 200 and "needs review" in r.text and "Pursue now" in r.text
    r = c.get(f"/r/{name}/study/{sid}")
    assert r.status_code == 200 and "Questions to investigate independently" in r.text and "base documents" in r.text
    r = c.post(f"/r/{name}/study/{sid}/rate", data={"aspect": "dataset_bias", "rating": "not_reported",
                                                     "reviewer": "alim", "rationale": "no class ratio"},
               follow_redirects=True)
    assert r.status_code == 200 and ">human<" in r.text
    bad = c.post(f"/r/{name}/study/{sid}/rate", data={"aspect": "dataset_bias", "rating": "met", "reviewer": "alim"})
    assert bad.status_code == 400  # a substantive rating needs a locator
    r = c.get(f"/r/{name}/report")
    assert r.status_code == 200 and "Findings &amp; checklist" in r.text and "12-aspect peer-review checklist" in r.text
    assert 'id="gaps"' in r.text and 'id="comparison"' in r.text
    for page in ("/", f"/r/{name}", f"/r/{name}/screen", f"/r/{name}/protocol", f"/r/{name}/findings"):
        assert f'href="/r/{name}/findings"' in c.get(page).text or page == "/", page
