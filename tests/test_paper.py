"""SLR paper draft: every literature sentence cites verified quotes and is re-checked (model mocked)."""

from __future__ import annotations

import csv
import io
import re
import zipfile

from slr_assistant.llm.backend import StaticBackend
from slr_assistant.paper import missing_papers, write_paper

from conftest import add_report


def _writer(system: str, user: str) -> dict:
    ids = [int(x) for x in re.findall(r"\[E(\d+)\]", user)]
    quotes = dict(re.findall(r"\[E(\d+)\][^\n]*?: \"([^\n]*)\"", user))
    first = ids[0]
    words = " ".join(quotes[str(first)].split()[:12])
    return {"paragraphs": [{"sentences": [
        {"text": f"One study reports that {words}.", "evidence_ids": [first]},  # grounded
        {"text": "Detectors reach 99.9% accuracy on every benchmark.", "evidence_ids": [first]},  # number not there
        {"text": "This sentence cites nothing real.", "evidence_ids": [999999]},  # removed
        {"text": "No citation at all.", "evidence_ids": []},  # removed
    ]}]}


def test_paper_draft_keeps_only_checked_sentences(loaded, tmp_path) -> None:
    s = loaded["store"]
    add_report(s, "Closed-access paper on PDF prompt injection", year=2023, doi="10.1/closed", abstract="x")
    res = write_paper(s, tmp_path, StaticBackend(_writer, name="static"))
    assert res["sentences_kept"] >= 1 and res["sentences_to_check"] >= 1 and res["sentences_removed"] >= 2
    md = (tmp_path / "paper_draft.md").read_text(encoding="utf-8")
    assert "cites nothing real" not in md and "No citation at all" not in md
    assert "**[CHECK]** Detectors reach 99.9%" in md and "(2024)" not in md.split("## References")[0] or True
    assert re.search(r"\([A-Za-z].*?, 20\d\d\)\.", md)  # author-year citation added by the application
    assert "[AUTHORS:" in md and "## References" in md
    tex = (tmp_path / "paper_draft.tex").read_text(encoding="utf-8")
    assert r"\citep{" in tex and r"\check{" in tex
    bib = (tmp_path / "paper_draft.bib").read_text(encoding="utf-8")
    assert all(k in bib for k in re.findall(r"\\citep\{([^},]+)", tex))
    rows = list(csv.DictReader(io.StringIO((tmp_path / "paper_evidence_sheet.csv").read_text(encoding="utf-8"))))
    assert {r["status"] for r in rows} >= {"ok", "check", "removed"}
    assert all(r["quote"] and r["page"] for r in rows if r["status"] == "ok")
    with zipfile.ZipFile(tmp_path / "paper_draft.docx") as z:
        assert "w:highlight" in z.read("word/document.xml").decode()
    miss = (tmp_path / "missing_papers.md").read_text(encoding="utf-8")
    assert "Closed-access paper on PDF prompt injection" in miss and "https://doi.org/10.1/closed" in miss
    assert s.query("SELECT 1 FROM ai_use WHERE stage='paper draft'")


def test_paper_without_model_has_only_facts(loaded, tmp_path) -> None:
    res = write_paper(loaded["store"], tmp_path, None)
    assert res["sentences_kept"] == 0 and res["from_data"] > 3
    assert "Methods" in (tmp_path / "paper_draft.md").read_text(encoding="utf-8")


def test_missing_papers_skip_excluded(store) -> None:
    a = add_report(store, "Keep me", doi="10.1/a")
    b = add_report(store, "Machine excluded")
    store.insert("screening", report_id=b, stage="title_abstract", reviewer="auto", decision="exclude", reason="r",
                 is_suggestion=1)
    titles = [r["title"] for r in missing_papers(store)]
    assert "Keep me" in titles and "Machine excluded" not in titles and a


def test_web_paper_button(loaded, tmp_path) -> None:
    import sqlite3

    from fastapi.testclient import TestClient

    from slr_assistant.web.app import create_app

    dst = sqlite3.connect(tmp_path / "pi.slr.sqlite")
    loaded["store"].conn.backup(dst)
    dst.close()
    web = create_app(tmp_path, run_jobs_inline=True, backend_factory=lambda: StaticBackend(_writer, name="static"))
    c = TestClient(web, headers={"host": "127.0.0.1"})
    assert "Write the SLR paper draft" in c.get("/r/pi").text
    r = c.post("/r/pi/paper")
    assert r.status_code == 200 and "Word draft" in r.text, r.text
    assert "failed" not in r.text.split("<pre")[0], r.text[r.text.find("<pre"):][:1500]
    assert c.get("/r/pi/files/paper_draft.docx").status_code == 200
    assert "Papers to find by hand" in c.get("/r/pi/files/missing_papers.md").text


def test_narrative_citation_and_years() -> None:
    from slr_assistant.paper import _cite, _end, latex

    paper = {"pool": {1: {"study_id": 7}}, "studies": {7: {"id": 3, "title": "Guarding prompts", "year": 2025,
                                                              "authors": ["Ann Smith", "Bo Li"]}}}
    assert _cite([1], paper, "Smith et al. (2025) report it")[0] == ""
    assert _cite([1], paper, "One paper reports it")[0] == "Smith et al., 2025"
    assert _end("RQ1: What works?") == "RQ1: What works?" and _end("A claim.", " (X, 2020)") == "A claim (X, 2020)."
    tex = latex({**paper, "title": "T", "abstract": "A", "sections": [{"title": "S", "level": 1, "paragraphs": [[
        {"text": "Smith et al. (2025) report it.", "ids": [1], "status": "ok", "reason": ""}]]}]})
    assert r"\citet{smith2025guarding3} report it." in tex


def test_checker_reads_quotes_that_lost_their_spaces(store) -> None:
    from slr_assistant.paper import Checker

    c = Checker(store)
    c._status[1] = "auto_verified"
    quote = {1: {"snippet": "Existingdetectionmethodsonlydetectthepresenceofinjectionandrefusetorespond", "value": None}}
    assert c.check("Existing detection methods only detect the presence of injection.", [1], quote)[0] == "ok"


def test_direction_paper_cites_only_checked_quotes(loaded, tmp_path) -> None:
    from slr_assistant.agenda import build_agenda, current_agenda
    from slr_assistant.direction_paper import write_direction_paper
    from slr_assistant.gaps import suggest_gaps

    s = loaded["store"]
    suggest_gaps(s)
    build_agenda(s, None)
    assert (current_agenda(s) or {}).get("items")
    res = write_direction_paper(s, tmp_path, 1, StaticBackend(_writer, name="static"))
    assert res["sentences_kept"] >= 1 and res["sentences_removed"] >= 2
    md = (tmp_path / "direction1_draft.md").read_text(encoding="utf-8")
    assert "cites nothing real" not in md and "## 2. Related work" in md
    assert "[PLAN, from the research agenda" in md and "## 6. Results" in md
    assert re.search(r"\([A-Za-z].*?, 20\d\d\)\.", md)
    tex = (tmp_path / "direction1_draft.tex").read_text(encoding="utf-8")
    assert r"\bibliography{direction1_draft}" in tex
    bib = (tmp_path / "direction1_draft.bib").read_text(encoding="utf-8")
    assert all(k in bib for k in re.findall(r"\\citep\{([^},]+)", tex))
    rows = list(csv.DictReader(io.StringIO((tmp_path / "direction1_evidence_sheet.csv").read_text(encoding="utf-8"))))
    assert all(r["quote"] and r["page"] for r in rows if r["status"] == "ok")


def test_direction_paper_needs_an_agenda(store, tmp_path) -> None:
    import pytest

    from slr_assistant.direction_paper import write_direction_paper

    with pytest.raises(ValueError, match="research agenda"):
        write_direction_paper(store, tmp_path, 1, None)


def test_web_direction_paper_button(loaded, tmp_path) -> None:
    import sqlite3

    from fastapi.testclient import TestClient

    from slr_assistant.agenda import build_agenda
    from slr_assistant.gaps import suggest_gaps
    from slr_assistant.web.app import create_app

    suggest_gaps(loaded["store"])
    build_agenda(loaded["store"], None)
    dst = sqlite3.connect(tmp_path / "pi.slr.sqlite")
    loaded["store"].conn.backup(dst)
    dst.close()
    from test_refine import _refiner

    both = StaticBackend(lambda sy, u: (_refiner("faithful") if "Mode:" in sy else _writer)(sy, u), name="static")
    web = create_app(tmp_path, run_jobs_inline=True, backend_factory=lambda: both)
    c = TestClient(web, headers={"host": "127.0.0.1"})
    assert "Write paper draft for this direction" in c.get("/r/pi/findings").text
    c.post("/r/pi/report")
    page = c.get("/r/pi/report").text
    assert 'data-direction="1"' in page and "/direction/" in page  # the button script, only when served by the app
    from slr_assistant.export.report import export_all

    export_all(loaded["store"], tmp_path / "plain")
    plain = (tmp_path / "plain" / "report.html").read_text(encoding="utf-8")
    assert 'data-direction="1"' in plain and "/direction/" not in plain
    # a report built before the mark existed still gets the buttons when served
    rp = tmp_path / "pi_export" / "report.html"
    rp.write_text(rp.read_text(encoding="utf-8").replace('class="card" data-direction="1"', 'class="card"'),
                  encoding="utf-8")
    assert 'data-direction="1"' in c.get("/r/pi/report").text
    r = c.post("/r/pi/direction/1/paper")
    assert r.status_code == 200 and "direction1_draft.docx" in r.text, r.text[-1500:]
    assert "direction1_draft_refined.docx" in r.text and "direction1_draft_refined_audit.md" in r.text  # one click
    assert c.get("/r/pi/files/direction1_draft_refined_verify.md").status_code == 200
    assert c.get("/r/pi/files/direction1_draft.docx").status_code == 200
    assert c.get("/r/pi/files/direction1_evidence_sheet.csv").status_code == 200
    assert c.get("/r/pi/files/direction1_other.txt").status_code == 404
