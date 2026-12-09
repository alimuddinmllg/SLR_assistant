"""Live checks against the real scholarly APIs. Deselected by default; run with `pytest -m live`
from a machine with internet access."""

import pytest

from slr_assistant.search import connectors as C
from slr_assistant.search.http import PoliteClient

pytestmark = pytest.mark.live


def test_live_openalex():
    r = C.search_openalex(PoliteClient(), '"prompt injection" AND detection', 2023, None, max_results=5)
    assert r.records and all(x["title"] for x in r.records)


def test_live_semantic_scholar():
    r = C.search_semantic_scholar(PoliteClient(), C.s2_query([["prompt injection"], ["detection"]]), 2023, None, 5)
    assert r.records


def test_live_arxiv():
    r = C.search_arxiv(PoliteClient(), 'all:"prompt injection" AND all:detection', None, None, max_results=5)
    assert r.records and all(x["arxiv_id"] for x in r.records)


def test_live_openalex_semantic_and_not_syntax():
    r = C.search_openalex_semantic(PoliteClient(), "Detection of prompt injection hidden in PDF documents", 2022, 2026, 5)
    assert r.records
    n = C.openalex_count(PoliteClient(), '("goal hijacking" AND PDF) NOT "prompt injection"')
    assert n >= 0


def test_live_term_expansion(tmp_path):
    from slr_assistant.db import Store
    from slr_assistant.models import Protocol
    from slr_assistant.protocol import save_protocol
    from slr_assistant.terms.expand import expand

    s = Store(tmp_path / "live.sqlite")
    s.init_project("live")
    save_protocol(s, Protocol(title="Detection of prompt injection hidden in PDF documents",
                              research_questions=["How accurately do detectors find prompt injection in PDFs?"],
                              search_terms=[["prompt injection"], ["PDF", "document"], ["detection", "defense"]],
                              year_from=2022, year_to=2026))
    res = expand(s, max_checks=15)
    assert res["base_count"] and res["accepted"] > 0
