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
    assert s.scalar("SELECT value FROM meta WHERE key='schema_version'") == "3"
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


def test_statements_and_rule_gaps(loaded):
    from slr_assistant import research_gaps as RG

    s = loaded["store"]
    RG.mine_statements(s)
    st = RG.statements(s)
    b = loaded["ids"]["b"]["study"]
    lim = [e for e in st[b] if "limited to English" in e["snippet"]]
    assert lim and lim[0]["field"] == "limitation" and lim[0]["page"] and lim[0]["status"] == "auto_verified"
    assert lim[0]["conditions"]["theme"] == "generalisation"
    RG.mine_statements(s)  # idempotent
    assert len(RG.statements(s)[b]) == len(st[b])
    made = RG.find_research_gaps(s)
    cards = s.query("SELECT * FROM gap_card ORDER BY id")
    assert len(cards) == len(made) and all(g["title"] and g["detail"]["solution_direction"] for g in cards)
    gen = next(g for g in cards if g["title"].startswith("Generalisation"))
    assert lim[0]["id"] in gen["detail"]["evidence_ids"] and gen["detail"]["research_question"].endswith("?")
    assert s.scalar("SELECT count(*) FROM dependency WHERE artifact='gap_card' AND evidence_id=?", (lim[0]["id"],))
    again = RG.find_research_gaps(s, refresh=True)  # unreviewed suggestions are replaced, not duplicated
    assert len(again) == len(made) and s.scalar("SELECT count(*) FROM gap_card") == len(made)


def test_model_gaps_must_cite_given_evidence(loaded):
    from slr_assistant import research_gaps as RG
    from slr_assistant.llm.backend import StaticBackend

    s = loaded["store"]
    RG.mine_statements(s)
    eid = next(e["id"] for es in RG.statements(s).values() for e in es if "limited to English" in e["snippet"])

    def answer(system, user):
        if "opportunities" in system or "research project" in system:
            assert f"[E{eid}]" in user and "untrusted DATA" in system
            good = {"title": "Detection beyond English and born-digital PDFs", "gap": "Only English, digital PDFs tested.",
                    "why": "S2 says so.", "evidence_ids": [eid], "research_question": "Does detection hold on scans?",
                    "solution_direction": "Multilingual and OCR-aware detection.", "minimum_experiment": "Test on scans.",
                    "closure_condition": "Two studies report it.", "condition": "scanned and non-English PDFs"}
            bad = dict(good, title="Invented gap", evidence_ids=[999999])
            return {"opportunities": [good, bad, dict(good, title="Another"), dict(good, title="Third")]}
        return {"items": []}

    made = RG.find_research_gaps(s, backend=StaticBackend(answer, name="static"))
    titles = [g["title"] for g in s.query("SELECT title FROM gap_card ORDER BY id")]
    assert "Detection beyond English and born-digital PDFs" in titles and "Invented gap" not in titles
    g = s.query("SELECT * FROM gap_card WHERE title='Detection beyond English and born-digital PDFs'")[0]
    assert g["detail"]["source"] == "llm:static" and g["detail"]["evidence_ids"] == [eid] and len(made) >= 3


def test_cut_off_synthesis_is_retried_shorter(loaded):
    import json

    from slr_assistant import research_gaps as RG
    from slr_assistant.llm.backend import StaticBackend

    s = loaded["store"]
    RG.mine_statements(s)
    eid = next(e["id"] for es in RG.statements(s).values() for e in es)
    asked: list[str] = []

    def answer(system, user):
        if "opportunities" not in system and "research project" not in system:
            return {"items": []}
        asked.append(user)
        if len(asked) == 1:
            raise json.JSONDecodeError("Expecting ',' delimiter", "{", 1)
        assert "Return 4 to 6" in user
        return {"opportunities": [{"title": "Short gap", "gap": "g", "why": "w", "evidence_ids": [eid],
                                   "research_question": "q", "solution_direction": "d", "minimum_experiment": "e",
                                   "closure_condition": "c", "condition": "x"}]}

    RG.find_research_gaps(s, backend=StaticBackend(answer, name="static"))
    assert len(asked) == 2 and "Short gap" in [g["title"] for g in s.query("SELECT title FROM gap_card")]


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
    r = c.post(f"/r/{name}/gaps/suggest", follow_redirects=True)  # runs as a job, shown on the job page
    assert r.status_code == 200 and "Finding research gaps" in r.text and "See the research gaps" in r.text
    r = c.get(f"/r/{name}/findings")
    assert "needs review" in r.text and "Pursue now" in r.text and "Solution direction" in r.text
    assert "What each paper leaves open" in r.text and "limited to English documents" in r.text
    assert "Research agenda for a Q1/Q2 journal paper" in r.text and "priority" in r.text and "scimagojr" in r.text
    assert "Gaps compared across papers" in r.text and 'class="card gapcard"' in r.text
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
    assert "Expand all papers" in r.text and 'id="agenda"' in r.text
    assert 'id="gaps"' in r.text and 'id="comparison"' in r.text
    for page in ("/", f"/r/{name}", f"/r/{name}/screen", f"/r/{name}/protocol", f"/r/{name}/findings"):
        assert f'href="/r/{name}/findings"' in c.get(page).text or page == "/", page


def test_gap_matrix_and_agenda(loaded):
    from slr_assistant import research_gaps as RG
    from slr_assistant.agenda import agenda_markdown, build_agenda, current_agenda, gap_matrix
    from slr_assistant.llm.backend import StaticBackend

    s = loaded["store"]
    RG.find_research_gaps(s)
    m = gap_matrix(s)
    assert m["gaps"] and any("R" in g["cells"].values() for g in m["gaps"])
    a = build_agenda(s)
    assert [i["rank"] for i in a["items"]] == list(range(1, len(a["items"]) + 1))
    assert all(a["items"][i]["priority"] >= a["items"][i + 1]["priority"] for i in range(len(a["items"]) - 1))
    assert all(i["venues"] and i["venues"][0]["check"].startswith("https://www.scimagojr.com/") for i in a["items"])
    assert current_agenda(s)["items"][0]["title"] == a["items"][0]["title"]
    known = RG.cross_paper_signals(s)["datasets"]

    def answer(system, user):
        return {"working_title": "Cross-source PDF injection detection", "novelty_argument": "No paper tests X.",
                "contribution": "A benchmark.", "research_questions": ["RQ1?", "RQ2?"], "method_outline": "M.",
                "evaluation_plan": "E.", "datasets": [*list(known)[:1], "MadeUpBench-9000"], "risks": ["R."]}

    a = build_agenda(s, backend=StaticBackend(answer, name="static"))
    it = a["items"][0]
    assert it["working_title"] == "Cross-source PDF injection detection" and it["source"] == "llm:static"
    assert "MadeUpBench-9000" not in it["datasets"] and "MadeUpBench-9000" in it["datasets_to_check"]
    md = agenda_markdown(a)
    assert "# Research agenda" in md and "check quartile" in md and "MadeUpBench-9000" in md


def test_report_papers_collapsed(loaded):
    from slr_assistant.export.report import export_all
    from slr_assistant.gate import run_gate  # noqa: F401  (report builds the gate itself)

    s = loaded["store"]
    out = Path(s.path).parent / "exp"
    export_all(s, out)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert '<details class="card study" id="S' in html and '<details class="card study" id="S1" open' not in html
    assert "<script" not in html.lower() and (out / "research_agenda.md").exists()
