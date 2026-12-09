"""Web interface: pages render, jobs run, screening decisions are stored, the report is served, only locally."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import respx
from fastapi.testclient import TestClient

from slr_assistant.db import Store
from slr_assistant.llm.backend import StaticBackend
from slr_assistant.search.http import PoliteClient
from slr_assistant.web.app import create_app, slugify

from conftest import PROTOCOL, add_report
from test_topic import LLM_PROTOCOL, _mock_sources


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    """Workspace with one review of three papers, ranked and pre-screened."""
    from slr_assistant import ranking as R
    from slr_assistant import screening as S
    from slr_assistant.models import Protocol
    from slr_assistant.protocol import save_protocol

    s = Store(tmp_path / "pi.slr.sqlite")
    s.init_project("pi review")
    save_protocol(s, Protocol(**PROTOCOL))
    add_report(s, "PDFGuard: Detecting Prompt Injection in PDF Documents", abstract="prompt injection detection in PDF "
               "documents with a detector evaluated on benign papers", doi="10.1/a", venue="CCS")
    add_report(s, "A Study of Coral Reefs", abstract="marine biology", year=2019)
    add_report(s, "<script>alert(1)</script> Injection", abstract="x")
    R.rank_all(s)
    S.suggest(s)
    s.close()
    return tmp_path


def client(ws: Path, **kw) -> TestClient:
    app = create_app(ws, client_factory=lambda: PoliteClient(sleep=lambda x: None),
                     backend_factory=kw.pop("backend_factory", lambda: None), run_jobs_inline=True)
    return TestClient(app, **kw)


def test_index_lists_reviews(ws: Path) -> None:
    r = client(ws).get("/")
    assert r.status_code == 200
    assert "Prompt-injection detection in PDF documents" in r.text
    assert 'href="/r/pi"' in r.text


def test_review_page(ws: Path) -> None:
    r = client(ws).get("/r/pi")
    assert r.status_code == 200 and "Research questions" in r.text and "PDFGuard" in r.text


def test_screen_page_escapes_titles(ws: Path) -> None:
    r = client(ws).get("/r/pi/screen")
    assert r.status_code == 200
    assert "<script>alert(1)</script>" not in r.text and "&lt;script&gt;alert(1)&lt;/script&gt;" in r.text
    assert r.text.index("PDFGuard") < r.text.index("Coral Reefs")  # most relevant first


def test_decide_and_filters(ws: Path) -> None:
    c = client(ws)
    s = Store(ws / "pi.slr.sqlite")
    rid = s.scalar("SELECT id FROM report WHERE title LIKE 'PDFGuard%'")
    s.close()
    r = c.post("/api/r/pi/decide", json={"report_id": rid, "decision": "include", "reviewer": "alim"})
    assert r.status_code == 200 and r.json()["decision"] == "include" and r.json()["counts"]["include"] == 1
    assert "PDFGuard" in c.get("/r/pi/screen?show=include").text
    assert "PDFGuard" not in c.get("/r/pi/screen?show=pending").text
    r = c.post("/api/r/pi/decide", json={"report_id": rid, "decision": "exclude", "reviewer": "bob"})
    assert r.json()["decision"] == "conflict"
    # rules of the core still apply
    assert c.post("/api/r/pi/decide", json={"report_id": rid, "decision": "include", "reviewer": ""}).status_code == 400
    assert c.post("/api/r/pi/decide", json={"report_id": rid, "decision": "exclude", "reviewer": "alim",
                                            "stage": "full_text"}).status_code == 400  # reason required
    assert c.post("/api/r/pi/decide", json={"report_id": rid, "decision": "include", "reviewer": "auto"}).status_code == 400


def test_protocol_edit_creates_version(ws: Path) -> None:
    c = client(ws)
    p = dict(PROTOCOL, title="Edited title")
    r = c.post("/r/pi/protocol", data={"content": json.dumps(p), "note": "tweak"}, follow_redirects=False)
    assert r.status_code == 303
    assert "Edited title" in c.get("/r/pi").text
    bad = c.post("/r/pi/protocol", data={"content": "{\"title\": \"x\"}", "note": ""})
    assert bad.status_code == 200 and "Not saved" in bad.text


def test_report_build_and_files(ws: Path) -> None:
    c = client(ws)
    assert c.get("/r/pi/files/report.html").status_code == 404
    r = c.post("/r/pi/report", follow_redirects=True)
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert c.get("/r/pi/files/slr_matrix.csv").status_code == 200
    assert c.get("/r/pi/files/prisma_2020_checklist.md").status_code == 200
    assert c.get("/r/pi/files/characteristics.docx").status_code == 200
    assert "PRISMA 2020 checklist" in c.get("/r/pi").text
    assert c.get("/r/pi/files/..%2Fpi.slr.sqlite").status_code == 404
    assert c.get("/r/pi/files/pi.slr.sqlite").status_code == 404


def test_unknown_or_bad_names(ws: Path) -> None:
    c = client(ws)
    assert c.get("/r/nope").status_code == 404
    assert c.get("/r/..%2F..%2Fetc").status_code == 404
    assert slugify("Fake Review Detection!") == "fake_review_detection"


def test_rejects_foreign_host_and_origin(ws: Path) -> None:
    c = client(ws)
    assert c.get("/", headers={"host": "evil.example"}).status_code == 403
    r = c.post("/api/r/pi/decide", headers={"origin": "https://evil.example"},
               json={"report_id": 1, "decision": "include", "reviewer": "x"})
    assert r.status_code == 403
    assert c.get("/", headers={"host": "127.0.0.1:8765"}).status_code == 200


@respx.mock
def test_topic_job_creates_review(tmp_path: Path) -> None:
    _mock_sources()
    c = client(tmp_path, backend_factory=lambda: StaticBackend(LLM_PROTOCOL))
    r = c.post("/reviews/topic", data={"topic": "prompt injection detection in PDFs", "name": "", "llm": "true",
                                       "max_results": "20"}, follow_redirects=False)
    assert r.status_code == 303
    job_id = r.headers["location"].rsplit("/", 1)[-1]
    j = c.get(f"/api/jobs/{job_id}").json()
    assert j["status"] == "done", j
    assert (tmp_path / "prompt_injection_detection_in_pdfs.slr.sqlite").exists()
    assert (tmp_path / "prompt_injection_detection_in_pdfs_export" / "report.html").exists()
    assert "Prompt injection detection in PDFs" in c.get("/r/prompt_injection_detection_in_pdfs").text
    assert c.get(f"/jobs/{job_id}").status_code == 200
    # a second review with the same name is refused
    assert c.post("/reviews/topic", data={"topic": "prompt injection detection in PDFs"}).status_code == 409


def test_pdf_job(tmp_path: Path, pdfs: dict[str, Path]) -> None:
    c = client(tmp_path)
    files = [("files", ("paper_a.pdf", pdfs["a"].read_bytes(), "application/pdf")),
             ("files", ("notes.txt", b"not a pdf", "text/plain"))]
    r = c.post("/reviews/pdfs", data={"topic": "prompt injection detection in PDF documents", "name": "seed"},
               files=files, follow_redirects=False)
    assert r.status_code == 303
    j = c.get(f"/api/jobs/{r.headers['location'].rsplit('/', 1)[-1]}").json()
    assert j["status"] == "done", j
    assert (tmp_path / "seed_pdfs" / "paper_a.pdf").exists() and not (tmp_path / "seed_pdfs" / "notes.txt").exists()
    page = c.get("/r/seed/screen").text
    assert "full text" in page
    assert (tmp_path / "seed_export" / "report.html").exists()


def test_failed_job_reports_error(tmp_path: Path, pdfs: dict[str, Path]) -> None:
    c = client(tmp_path)
    r = c.post("/reviews/pdfs", data={"review": "missing"},
               files=[("files", ("a.pdf", pdfs["a"].read_bytes(), "application/pdf"))])
    assert r.status_code == 404


def test_health(ws: Path) -> None:
    assert client(ws).get("/healthz").json()["ok"] is True
