"""`slr topic`: protocol drafting from a topic and the one-command live search (APIs mocked)."""

from __future__ import annotations

import json

import httpx
import respx
from typer.testing import CliRunner

from slr_assistant.cli import app
from slr_assistant.db import Store
from slr_assistant.llm.backend import OllamaBackend, StaticBackend, _strip_fences
from slr_assistant.search.http import PoliteClient
from slr_assistant.topic import draft_protocol, rule_blocks, run_topic

from test_search import ATOM, OA_WORK

LLM_PROTOCOL = {
    "title": "Prompt injection detection in PDFs",
    "research_questions": ["How accurate are detectors of prompt injection hidden in PDFs?", "  "],
    "inclusion_criteria": ["detection of prompt injection"],
    "exclusion_criteria": ["image jailbreak only"],
    "concept_blocks": [["prompt injection", "\"indirect prompt injection\"", "prompt injection"],
                       ["PDF", "document AND file"], [], ["a term that is far too long to be a real search phrase"]],
}


def test_rule_blocks_split_topic_into_concepts() -> None:
    assert rule_blocks("fake review detection") == [["fake review"], ["detection"]]
    assert rule_blocks("prompt injection detection in PDF documents") == [["prompt injection detection"],
                                                                         ["PDF documents"]]
    assert rule_blocks("graph neural networks for fraud detection using transactions") == [
        ["graph neural networks"], ["fraud detection"], ["transactions"]]


def test_draft_protocol_cleans_model_output() -> None:
    p, by = draft_protocol("prompt injection in PDFs", StaticBackend(LLM_PROTOCOL, name="ollama:test"))
    assert by == "ollama:test"
    assert p.search_terms == [["prompt injection", "indirect prompt injection"], ["PDF", "document file"]]
    assert p.research_questions == ["How accurate are detectors of prompt injection hidden in PDFs?"]


def test_draft_protocol_falls_back_to_rules() -> None:
    notes: list[str] = []

    def boom(system: str, user: str) -> dict:
        raise ValueError("bad JSON")

    p, by = draft_protocol("fake review detection", StaticBackend(boom), log=notes.append)
    assert by == "rules" and p.search_terms == [["fake review"], ["detection"]]
    assert notes and "rules" in notes[0]
    p2, by2 = draft_protocol("fake review detection", StaticBackend({"concept_blocks": []}))
    assert by2 == "rules"


def _mock_sources() -> None:
    respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(200, json={"results": [OA_WORK], "meta": {"next_cursor": None}}))
    s2 = {"paperId": "p1", "title": "Detecting Prompt Injection in PDFs", "year": 2024, "venue": "CCS",
          "abstract": "We detect prompt injection hidden in PDF documents.",
          "externalIds": {"DOI": "10.1145/3658644.3690291"}, "authors": [{"name": "Jane Doe"}]}
    respx.get("https://api.semanticscholar.org/graph/v1/paper/search/bulk").mock(
        return_value=httpx.Response(200, json={"data": [s2], "token": None}))
    respx.get("https://export.arxiv.org/api/query").mock(return_value=httpx.Response(200, text=ATOM))


@respx.mock
def test_run_topic_end_to_end(tmp_path) -> None:
    _mock_sources()
    s = Store(tmp_path / "t.sqlite")
    res = run_topic(s, "prompt injection detection in PDF documents",
                    backend=StaticBackend(LLM_PROTOCOL), client=PoliteClient(sleep=lambda x: None),
                    expand_terms=False, semantic=False, out_dir=str(tmp_path / "out"))
    assert res["protocol_drafted_by"] == "static"
    assert [x["n"] for x in res["searches"]] == [1, 1, 1]
    assert res["top"] and res["top"][0]["relevance"] > 0
    assert sum(res["screening_suggestions"].values()) == s.scalar("SELECT count(*) FROM report")
    assert (tmp_path / "out" / "report.html").exists()
    assert s.project()["mode"] == "exploration"
    log = s.query("SELECT action FROM audit_log WHERE action='topic.protocol'")
    assert log


@respx.mock
def test_run_topic_reports_failed_source(tmp_path) -> None:
    _mock_sources()
    respx.get("https://export.arxiv.org/api/query").mock(return_value=httpx.Response(403, text="blocked"))
    s = Store(tmp_path / "t.sqlite")
    res = run_topic(s, "fake review detection", client=PoliteClient(sleep=lambda x: None),
                    expand_terms=False, semantic=False)
    arxiv = next(x for x in res["searches"] if x["source"] == "arxiv")
    assert "error" in arxiv
    assert res["protocol_drafted_by"] == "rules"


@respx.mock
def test_topic_cli_without_model(tmp_path) -> None:
    _mock_sources()
    r = CliRunner().invoke(app, ["--db", str(tmp_path / "c.sqlite"), "topic", "fake review detection", "--no-llm",
                                 "--no-expand", "--no-semantic", "--out-dir", str(tmp_path / "o")])
    assert r.exit_code == 0, r.output + str(r.exception)
    out = json.loads(r.output[r.output.index("{"):])
    assert out["protocol"]["search_terms"] == [["fake review"], ["detection"]]


@respx.mock
def test_ollama_backend_turns_thinking_off_and_retries_without_it() -> None:
    calls = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return httpx.Response(200, json={"message": {"content": "```json\n{\"ok\": true}\n```"}})

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=reply)
    b = OllamaBackend("qwen2.5:7b", host="http://127.0.0.1:11434")
    assert b.complete_json("s", "u", {"type": "object"}) == {"ok": True}
    assert calls[0]["think"] is False and "think" not in calls[1]
    assert b.complete_json("s", "u", {"type": "object"}) == {"ok": True}
    assert len(calls) == 3  # the switch is remembered


def test_strip_fences() -> None:
    assert _strip_fences("<think>hmm</think>\n{\"a\": 1}") == "{\"a\": 1}"
    assert _strip_fences("{\"a\": 1}") == "{\"a\": 1}"
