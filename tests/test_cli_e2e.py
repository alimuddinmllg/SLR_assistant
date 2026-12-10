"""End-to-end through the CLI: a formal review from protocol to submission gate, APIs mocked."""

import json
import shutil

import httpx
import respx
from typer.testing import CliRunner

from slr_assistant.cli import app
from slr_assistant.db import Store

from conftest import PROTOCOL
from test_search import ATOM, OA_WORK

runner = CliRunner()


def run(db, *args, ok=True):
    r = runner.invoke(app, ["--db", str(db), *args])
    if ok:
        assert r.exit_code == 0, r.output + str(r.exception)
    return r


def test_explore_one_shot(tmp_path, pdfs):
    d = tmp_path / "pdfs"
    d.mkdir()
    for k in ("a", "b", "c", "scan"):
        shutil.copy(pdfs[k], d / f"{k}.pdf")
    (d / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    proto = tmp_path / "protocol.json"
    proto.write_text(json.dumps(PROTOCOL))
    db = tmp_path / "x.sqlite"
    r = run(db, "explore", str(d), str(proto), "--out-dir", str(tmp_path / "out"))
    res = json.loads(r.output)
    errors = [p for p in res["papers"] if "error" in p]
    assert [p["pdf"] for p in errors] == ["broken.pdf"]
    assert (tmp_path / "out" / "report.html").exists()
    s = Store(db)
    assert s.scalar("SELECT count(*) FROM report") == 4
    assert s.scalar("SELECT count(*) FROM evidence WHERE status='rejected'") == 0
    st = json.loads(run(db, "status").output)
    assert st["documents"] == 4 and st["evidence"]["auto_verified"] > 50


@respx.mock
def test_formal_review_via_cli(tmp_path, pdfs):
    db = tmp_path / "f.sqlite"
    proto = tmp_path / "p.json"
    proto.write_text(json.dumps(PROTOCOL))
    run(db, "init", "Formal PI review", "--mode", "formal")
    run(db, "protocol", "set", str(proto))
    r = run(db, "search", "openalex", ok=False)
    assert "freeze" in r.output  # formal mode refuses unfrozen searches (logged as error in output)
    run(db, "protocol", "freeze", "--registration", "https://osf.io/abc12")
    q = json.loads(run(db, "protocol", "queries").output)
    assert q["semantic_scholar"].startswith('("prompt injection" | "indirect prompt injection") +')

    respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(200, json={"results": [OA_WORK], "meta": {"next_cursor": None}}))
    s2 = {"paperId": "p1", "title": "Detecting Prompt Injection in PDFs", "year": 2024, "venue": "CCS",
          "externalIds": {"DOI": "10.1145/3658644.3690291"}, "authors": [{"name": "Jane Doe"}]}
    respx.get("https://api.semanticscholar.org/graph/v1/paper/search/bulk").mock(
        return_value=httpx.Response(200, json={"data": [s2], "token": None}))
    respx.get("https://export.arxiv.org/api/query").mock(return_value=httpx.Response(200, text=ATOM))
    o = run(db, "search", "all").output
    out = json.loads(o[o.index("["):])  # a stderr note may precede the JSON on older Click
    assert [o["n"] for o in out] == [1, 1, 1]
    dd = json.loads(run(db, "dedup").output)
    assert dd["counts"]["records"] == 3 and dd["counts"]["reports"] == 2  # OA + S2 share a DOI

    s = Store(db)
    rid = s.scalar("SELECT id FROM report WHERE doi='10.1145/3658644.3690291'")
    run(db, "ingest", str(rid), str(pdfs["a"]))
    ex = json.loads(run(db, "extract").output)
    assert ex[str(rid)]["rejected"] == 0
    run(db, "appraise")
    run(db, "rank")
    ranked = json.loads(run(db, "ranked", "--dimension", "relevance", "--rq", "2").output)
    assert len(ranked) == 2
    run(db, "screen", "suggest")
    run(db, "screen", "decide", str(rid), "include", "--reviewer", "alim")
    r = run(db, "screen", "decide", str(rid), "exclude", "--reviewer", "alim", "--stage", "full_text", ok=False)
    assert r.exit_code == 1 and "reason" in r.output
    run(db, "screen", "decide", str(rid), "include", "--reviewer", "alim", "--stage", "full_text")
    sid = s.scalar("SELECT study_id FROM report WHERE id=?", (rid,))
    e = s.scalar("SELECT id FROM evidence WHERE study_id=? AND field='random_split'", (sid,))
    r = run(db, "rate", str(sid), "data_leakage", "met", "--reviewer", "alim", ok=False)
    assert r.exit_code == 1
    run(db, "rate", str(sid), "data_leakage", "not_met", "--reviewer", "alim", "--evidence", str(e))
    f1 = s.scalar("SELECT id FROM evidence WHERE study_id=? AND field='f1' AND row_header='PDFGuard (ours)'", (sid,))
    run(db, "evidence", "confirm", str(f1), "--reviewer", "alim")
    run(db, "claim", "add", "PDFGuard reports F1 0.962 on an internal random split.", "--evidence", str(f1))
    run(db, "claim", "approve", "1", "--reviewer", "alim")
    run(db, "gap", "create", "--rq", "2", "--population", "benign scientific PDFs", "--condition", "independent source",
        "--comparator", "PDF detectors", "--outcome", "false positive rate", "--min-experiment", "FPR on 2k PDFs; 8 GB",
        "--closure", "two studies report it")
    gi = json.loads(run(db, "gap", "investigate", "1").output)
    assert "strength" in gi
    corr = json.loads(run(db, "evidence", "correct", str(f1), "--reviewer", "alim", "--conditions",
                          '{"split_level": "variant"}').output)
    assert "claim:1" in corr["flagged_for_update"]
    assert json.loads(run(db, "gap", "map").output)[0]["gap_id"] == 1
    g = run(db, "gate", "check").output
    assert "not submission-ready" in g and "[x] 1. Protocol registered" in g
    paths = json.loads(run(db, "export", "all", str(tmp_path / "exp")).output)
    assert set(paths) >= {"report.html", "slr_matrix.csv", "prisma_flow.svg", "search_log.md", "synthesis.md"}
    assert "needs review" in open(paths["synthesis.md"], encoding="utf-8").read()
    log = open(paths["search_log.md"], encoding="utf-8").read()
    assert "semantic_scholar" in log and "submittedDate" in log
    run(db, "export", "bundle", str(tmp_path / "pkg.zip"), "--doi", "10.5281/zenodo.1")
    audit = {r["action"] for r in s.query("SELECT action FROM audit_log")}
    assert {"protocol.freeze", "search.run", "dedup.run", "document.ingest", "extract.report", "screening.decide",
            "appraisal.rate", "evidence.correct", "claim.approve", "gap.investigate", "export.bundle"} <= audit
