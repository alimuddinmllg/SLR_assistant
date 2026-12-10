from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from slr_assistant.db import Store  # noqa: E402
from slr_assistant.models import Protocol  # noqa: E402
from slr_assistant.protocol import save_protocol  # noqa: E402

import pdfgen  # noqa: E402

PROTOCOL = dict(
    title="Prompt-injection detection in PDF documents",
    research_questions=[
        "How accurately do detectors identify prompt injection hidden in PDF documents?",
        "How well do PDF prompt-injection detectors generalise to documents from independent sources?",
    ],
    inclusion_criteria=["detection of prompt injection in documents or PDFs", "reports quantitative evaluation"],
    exclusion_criteria=["image jailbreak only", "survey without experiments"],
    search_terms=[["prompt injection", "indirect prompt injection"], ["PDF", "document"], ["detection", "detector"]],
    year_from=2022, year_to=2026,
    project_resources={"datasets": ["CrackedPDFs"], "gpu_gb": 16},
)


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """No test reaches the network unless it mocks it (respx) or is marked live, nor finds a real local model."""
    monkeypatch.setenv("SLR_OFFLINE", "1")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path_factory.getbasetemp()))
    monkeypatch.setenv("SLR_NO_USER_ENV", "1")  # never pick up the developer's own saved key
    monkeypatch.setenv("SLR_STRATA_AUTOSTART", "0")  # tests never start a real model
    for k in ("SLR_LLM_API_KEY", "STRATA_API_KEY", "SLR_LLM_BASE_URL", "SLR_LLM_BACKEND"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(scope="session")
def pdfs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("pdfs")
    v1, v2 = pdfgen.two_versions(d / "v1.pdf", d / "v2.pdf")
    return {
        "a": pdfgen.paper_a(d / "paper_a.pdf"),
        "b": pdfgen.paper_b(d / "paper_b.pdf"),
        "c": pdfgen.paper_c(d / "paper_c.pdf"),
        "scan": pdfgen.paper_scanned(d / "scan.pdf", d),
        "v1": v1, "v2": v2,
    }


@pytest.fixture
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "t.sqlite")
    s.init_project("test review")
    save_protocol(s, Protocol(**PROTOCOL))
    yield s
    s.close()


def add_report(store: Store, title: str, **kw) -> int:
    """Insert a record and reconcile it; returns the report id."""
    from slr_assistant.db import now
    from slr_assistant.dedup import dedup

    run = store.insert("search_run", source=kw.pop("source", "test"), query_sent="q", executed_at=now(), status="ok",
                       kind=kw.pop("kind", "database"), n_results=1)
    rec = dict(source="test", title=title, authors=kw.pop("authors", ["A. Author"]), year=kw.pop("year", 2024))
    rec.update(kw)
    store.insert("record", search_run_id=run, **rec)
    dedup(store)
    return store.scalar("SELECT report_id FROM record WHERE search_run_id=?", (run,))


@pytest.fixture
def loaded(store: Store, pdfs: dict[str, Path]) -> dict:
    """Store with papers A, B, C ingested, extracted and auto-appraised."""
    from slr_assistant.appraisal import auto_appraise
    from slr_assistant.extract.pipeline import extract_report
    from slr_assistant.ingest import ingest_pdf

    ids = {}
    titles = {"a": ("PDFGuard: Detecting Prompt Injection in PDF Documents", 2024),
              "b": ("Robust Cross-Source Evaluation of PDF Prompt-Injection Detectors", 2025),
              "c": ("Ranking Pairs of Clean and Injected PDFs with Contrastive Embeddings", 2025)}
    for k, (t, y) in titles.items():
        rid = add_report(store, t, year=y, abstract=f"{t}. prompt injection detection in PDF documents")
        ingest_pdf(store, rid, pdfs[k])
        extract_report(store, rid)
        sid = store.scalar("SELECT study_id FROM report WHERE id=?", (rid,))
        auto_appraise(store, sid)
        ids[k] = {"report": rid, "study": sid}
    return {"store": store, "ids": ids}
