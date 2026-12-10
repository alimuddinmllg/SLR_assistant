"""`slr auto`: the whole review from one topic (APIs mocked)."""

from __future__ import annotations

import json

import httpx
import respx
from typer.testing import CliRunner

from slr_assistant.auto import model_screen, run_auto
from slr_assistant.cli import app
from slr_assistant.db import Store
from slr_assistant.llm.backend import StaticBackend
from slr_assistant.search.http import PoliteClient

from conftest import add_report
from test_topic import _mock_sources


def _mock_pdfs(pdfs) -> None:
    respx.get(url__regex=r"https://(export\.)?arxiv\.org/pdf/.*").mock(
        return_value=httpx.Response(200, content=pdfs["a"].read_bytes()))
    respx.get(url__regex=r"https://(?!api\.|export\.).*").mock(return_value=httpx.Response(404))


@respx.mock
def test_run_auto_goes_from_topic_to_report(tmp_path, pdfs) -> None:
    _mock_sources()
    _mock_pdfs(pdfs)
    s = Store(tmp_path / "t.slr.sqlite")
    logs: list[str] = []
    res = run_auto(s, "prompt injection detection in PDF documents", client=PoliteClient(sleep=lambda x: None),
                   pdf_dir=tmp_path / "pdfs", out_dir=tmp_path / "out", expand_terms=False, semantic=False,
                   log=logs.append)
    assert any("step 7 of 7" in m for m in logs) and logs[-1] == "done"
    assert (tmp_path / "out" / "report.html").exists()
    steps = (tmp_path / "out" / "next_steps.md").read_text(encoding="utf-8")
    assert "Screening" in steps and "needs review" in steps
    # nothing in the run is a human decision
    assert s.scalar("SELECT count(*) FROM screening WHERE is_suggestion=0") == 0
    assert res["still_to_check"]["human_screened"] == 0
    assert s.query("SELECT 1 FROM audit_log WHERE action='auto.run'")


def test_model_screen_only_touches_unclear_and_keeps_suggestions(store) -> None:
    a = add_report(store, "Prompt injection detector", abstract="We detect prompt injection.")
    b = add_report(store, "Cooking with herbs", abstract=None)
    c = add_report(store, "Already included", abstract="x")
    for rid, d in ((a, "unclear"), (b, "unclear"), (c, "include")):
        store.insert("screening", report_id=rid, stage="title_abstract", reviewer="auto", decision=d,
                     reason="rule", is_suggestion=1)
    ans = {"items": [{"id": a, "decision": "include", "reason": "on topic"},
                     {"id": b, "decision": "exclude", "reason": "off topic"},
                     {"id": c, "decision": "exclude", "reason": "not asked"}]}
    counts = model_screen(store, StaticBackend(ans))
    got = {r["report_id"]: (r["decision"], r["reason"]) for r in store.query(
        "SELECT report_id, decision, reason FROM screening WHERE reviewer='auto'")}
    assert got[a] == ("include", "model: on topic")
    assert got[b][0] == "unclear"  # no abstract: an exclusion is not trusted
    assert got[c] == ("include", "rule")  # not sent to the model
    assert counts["include"] == 1
    assert store.scalar("SELECT count(*) FROM screening WHERE is_suggestion=0") == 0


@respx.mock
def test_web_whole_review_button(tmp_path, pdfs) -> None:
    from fastapi.testclient import TestClient

    from slr_assistant.web.app import create_app

    _mock_sources()
    _mock_pdfs(pdfs)
    web = create_app(tmp_path, run_jobs_inline=True, backend_factory=lambda: None,
                     client_factory=lambda: PoliteClient(sleep=lambda x: None))
    c = TestClient(web, headers={"host": "127.0.0.1"})
    r = c.post("/reviews/topic", data={"topic": "prompt injection detection in PDF documents", "name": "pi",
                                      "full": "true", "max_papers": "5"})
    assert r.status_code == 200 and "Whole review from topic" in r.text and "See the research agenda" in r.text
    assert (tmp_path / "pi_export" / "next_steps.md").exists()


@respx.mock
def test_auto_cli(tmp_path, pdfs, monkeypatch) -> None:
    _mock_sources()
    _mock_pdfs(pdfs)
    monkeypatch.setattr("slr_assistant.search.http.time.sleep", lambda x: None, raising=False)
    db = tmp_path / "fn.slr.sqlite"
    r = CliRunner().invoke(app, ["--db", str(db), "auto", "fake news health detection", "--no-llm", "--no-expand",
                                 "--papers", "3"])
    assert r.exit_code == 0, r.output
    assert "still_to_check" in json.loads(r.stdout[r.stdout.index("{"):])
    assert (tmp_path / "fn_export" / "next_steps.md").exists()


@respx.mock
def test_finish_existing_review_without_searching(tmp_path, pdfs) -> None:
    from fastapi.testclient import TestClient

    from slr_assistant.web.app import create_app

    _mock_sources()
    _mock_pdfs(pdfs)
    s = Store(tmp_path / "old.slr.sqlite")
    from slr_assistant.topic import run_topic

    run_topic(s, "prompt injection detection in PDF documents", client=PoliteClient(sleep=lambda x: None),
              expand_terms=False, semantic=False)
    n = s.scalar("SELECT count(*) FROM record")
    s.close()
    web = create_app(tmp_path, run_jobs_inline=True, backend_factory=lambda: None,
                     client_factory=lambda: PoliteClient(sleep=lambda x: None))
    c = TestClient(web, headers={"host": "127.0.0.1"})
    assert "Finish the whole review" in c.get("/r/old").text
    r = c.post("/r/old/auto", data={"max_papers": "5"})
    assert r.status_code == 200 and "already found" in r.text
    s = Store(tmp_path / "old.slr.sqlite")
    assert s.scalar("SELECT count(*) FROM record") == n  # no new search
    assert (tmp_path / "old_export" / "next_steps.md").exists()
