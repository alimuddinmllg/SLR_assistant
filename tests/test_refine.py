"""v1.4: refine a draft with the writing rules, verify every edit in code, audit claims, journal check (model
mocked)."""

from __future__ import annotations

import csv
import io
import json
import re

import httpx
import respx
from test_paper import _writer

from slr_assistant.llm.backend import StaticBackend
from slr_assistant.paper import write_paper
from slr_assistant.refine import _group_problem, module, run, system_prompt


def _sentences(user: str) -> list[tuple[int, str]]:
    return [(int(n), t) for n, t in re.findall(r"^\[(\d+)\] (.*)$", user, re.M)]


def _refiner(mode: str):
    def answer(system: str, user: str) -> dict:
        if "Mode: Refine" in system:
            sents = _sentences(user)
            out = []
            for n, t in sents:
                if mode == "faithful":
                    t = t.replace("One study reports that", "One study states that")
                elif mode == "numbers":
                    t = re.sub(r"\d+(\.\d+)?", "42", t)
                elif mode == "negation":
                    t = "It is not the case that " + t[0].lower() + t[1:]
                out.append({"text": t, "from": [n]})
            if mode == "drop" and len(out) > 1:
                out = out[:-1]
            return {"sentences": out, "notes": [{"sentence": 1, "type": "science", "note": "Scope is wider than "
                                                 "the quote."}]}
        if "claim table" in system:
            n = len(re.findall(r"^\[\d+\] CLAIM:", user, re.M))
            return {"claims": [{"n": i, "support": "supported", "reason": "quote says so"} for i in range(1, n + 1)]}
        if "prose table" in system:
            text = user.split(">>\n", 1)[1]
            return {"issues": [{"excerpt": " ".join(text.split()[:6]), "problem": "vague", "fix": "be specific",
                                "type": "clarity"},
                               {"excerpt": "a sentence the draft never had", "problem": "x", "fix": "y",
                                "type": "style"}]}
        if "venue requirements" in system:
            return {"requirements": [
                {"requirement": "Abstract at most 5 words", "level": "mandatory", "topic": "abstract", "limit": 5,
                 "quote": "Abstracts must not exceed 5 words"},
                {"requirement": "Invented rule", "level": "mandatory", "topic": "other",
                 "quote": "this text is not on the page"}]}
        raise AssertionError(system[:80])
    return answer


def _draft(loaded, tmp_path):
    write_paper(loaded["store"], tmp_path, StaticBackend(_writer, name="static"))
    assert (tmp_path / "paper_draft.json").exists()
    return loaded["store"]


def test_rules_are_loaded_by_module() -> None:
    assert "Academic Writing Refiner" in system_prompt()
    assert module("A").startswith("## Module A") and "Module B" not in module("A")
    assert "Module D" in system_prompt("D") and "Module C" not in system_prompt("D")


def test_faithful_refine_keeps_citations_and_writes_verify(loaded, tmp_path) -> None:
    s = _draft(loaded, tmp_path)
    res = run(s, tmp_path, "paper_draft", StaticBackend(_refiner("faithful"), name="static"), ("refine", "audit"))
    assert res["refine"]["edited"] >= 1
    md = (tmp_path / "paper_draft_refined.md").read_text(encoding="utf-8")
    assert "One study states that" in md and "One study reports that" not in md
    assert re.search(r"\([A-Za-z].*?, 20\d\d\)\.", md)  # citations re-attached by the application
    before = json.loads((tmp_path / "paper_draft.json").read_text(encoding="utf-8"))
    after = json.loads((tmp_path / "paper_draft_refined.json").read_text(encoding="utf-8"))

    def cited(p):
        return sorted(i for sec in p["sections"] for q in sec["paragraphs"] for x in q
                      if x["status"] in ("ok", "check") for i in x["ids"])
    assert set(cited(after)) == set(cited(before))
    ver = (tmp_path / "paper_draft_refined_verify.md").read_text(encoding="utf-8")
    assert "Scope is wider than the quote" in ver and "Not checked" in ver
    rows = list(csv.DictReader(io.StringIO((tmp_path / "paper_draft_refined_changes.csv").read_text("utf-8"))))
    assert any("states that" in r["refined"] and "reports that" in r["draft"] for r in rows)
    audit = (tmp_path / "paper_draft_refined_audit.md").read_text(encoding="utf-8")
    assert "## Claim table" in audit and "| partial:" in audit  # [CHECK] sentences are never rated 'supported'
    assert "a sentence the draft never had" not in audit
    assert s.query("SELECT 1 FROM ai_use WHERE stage='refine and audit the draft'")


def test_changed_numbers_negations_and_drops_are_restored(loaded, tmp_path) -> None:
    s = _draft(loaded, tmp_path)
    draft = (tmp_path / "paper_draft.md").read_text(encoding="utf-8")
    for mode in ("numbers", "negation", "drop"):
        run(s, tmp_path, "paper_draft", StaticBackend(_refiner(mode), name="static"), ("refine",))
        md = (tmp_path / "paper_draft_refined.md").read_text(encoding="utf-8")
        body = lambda t: t.split("## Abstract", 1)[1]  # noqa: E731
        assert body(md) == body(draft), mode
        ver = (tmp_path / "paper_draft_refined_verify.md").read_text(encoding="utf-8")
        assert "kept the original wording" in ver or "restored" in ver, mode


def test_group_problem_rules() -> None:
    paper = {"pool": {}, "studies": {}}
    assert "numbers" in _group_problem(paper, None, [{"status": "data"}], ["F1 was 0.80."], [], "F1 was 0.81.",
                                       "F1 was 0.80.")
    assert "hedge" in _group_problem(paper, None, [{"status": "data"}], ["It improves."], [], "It may improve.",
                                     "It improves.")
    assert _group_problem(paper, None, [{"status": "data"}], ["Reviewers screened 120 reports."], [],
                          "120 reports were screened by reviewers.", "Reviewers screened 120 reports.") == ""


@respx.mock
def test_journal_check_quotes_only_the_page(loaded, tmp_path) -> None:
    from slr_assistant.search.http import PoliteClient

    s = _draft(loaded, tmp_path)
    respx.get("https://journal.example/guide").mock(return_value=httpx.Response(
        200, text="<html><body><h1>Guide</h1><p>Abstracts must not exceed 5 words.</p></body></html>"))
    res = run(s, tmp_path, "paper_draft", StaticBackend(_refiner("faithful"), name="static"), ("journal",),
              venue="Example Journal", url="https://journal.example/guide", client=PoliteClient())
    j = (tmp_path / "paper_draft_journal_check.md").read_text(encoding="utf-8")
    assert "Abstract at most 5 words | mandatory | not met" in j and "Invented rule" not in j
    assert "No author placeholders left" in j and "quartile" in j
    assert "1 requirements quoted" in res["journal"]["page"]


def test_journal_check_without_link_marks_rules_unverified(loaded, tmp_path) -> None:
    s = _draft(loaded, tmp_path)
    run(s, tmp_path, "paper_draft", None, ("journal",), venue="Example Journal")
    j = (tmp_path / "paper_draft_journal_check.md").read_text(encoding="utf-8")
    assert "unverified" in j and "official guidelines not read" in j


def test_web_refine_form(loaded, tmp_path) -> None:
    import sqlite3

    from fastapi.testclient import TestClient

    from slr_assistant.web.app import create_app

    dst = sqlite3.connect(tmp_path / "pi.slr.sqlite")
    loaded["store"].conn.backup(dst)
    dst.close()
    web = create_app(tmp_path, run_jobs_inline=True,
                     backend_factory=lambda: StaticBackend(lambda sy, u: (_writer if "Mode:" not in sy
                                                                          else _refiner("faithful"))(sy, u),
                                                           name="static"))
    c = TestClient(web, headers={"host": "127.0.0.1"})
    assert "Polish and check a draft" not in c.get("/r/pi").text
    c.post("/r/pi/paper")
    assert "Polish and check a draft" in c.get("/r/pi").text
    r = c.post("/r/pi/refine", data={"draft": "paper_draft", "do_refine": "true", "do_audit": "true"})
    assert r.status_code == 200 and "paper_draft_refined.docx" in r.text, r.text[-1500:]
    assert c.get("/r/pi/files/paper_draft_refined_verify.md").status_code == 200
    assert c.get("/r/pi/files/paper_draft_refined_audit.csv").status_code == 200
    assert c.post("/r/pi/refine", data={"draft": "../x"}).status_code == 400
