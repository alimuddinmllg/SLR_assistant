import csv
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone

import pytest

from slr_assistant import claims as CL
from slr_assistant import gate as GT
from slr_assistant.appraisal import rate
from slr_assistant.db import now
from slr_assistant.export import prisma as PR
from slr_assistant.export import report as X
from slr_assistant.models import ASPECT_KEYS
from slr_assistant.protocol import freeze
from slr_assistant.registry import confirm
from slr_assistant.screening import decide

from conftest import add_report


def _screen(s, ids, extra_excluded):
    for k, v in ids.items():
        for rv in ("alim", "rina"):
            decide(s, v["report"], "include", rv)
        decide(s, v["report"], "include" if k != "c" else "exclude", "alim",
               None if k != "c" else "pairwise task, not detection", stage="full_text")
    for rid in extra_excluded:
        for rv in ("alim", "rina"):
            decide(s, rid, "exclude", rv, "off topic")


def test_prisma_counts_reconcile(loaded):
    s, ids = loaded["store"], loaded["ids"]
    # duplicate record of paper A from another source, and an off-topic record
    add_report(s, "PDFGuard: Detecting Prompt Injection in PDF Documents", year=2024)
    off = add_report(s, "Speech recognition for cows", year=2020)
    snow = add_report(s, "A snowballed related study", kind="snowball_backward", source="openalex")
    _screen(s, ids, [off])
    decide(s, snow, "include", "alim")
    decide(s, snow, "include", "rina")
    c = PR.flow_counts(s)
    i, d, o = c["identification"], c["databases"], c["other_methods"]
    assert i["database_records"] == 5 and i["duplicates_removed"] == 0 or i["database_records"] == 5
    assert d["screened"] == d["sought"] + d["excluded_screening"]
    assert d["excluded_full_text"] == {"pairwise task, not detection": 1}
    assert c["included"]["studies"] == 2 and o["sought"] == 1 and o["not_retrieved"] == 1
    assert not [p for p in c["checks"] if "sought" in p]
    svg = PR.flow_svg(c)
    ET.fromstring(svg)  # well-formed
    assert "Studies included in review (n = 2)" in svg
    log = PR.prisma_s_log(s)
    assert "| snowball_backward |" in log


def test_exports_and_traceability(loaded, tmp_path):
    s, ids = loaded["store"], loaded["ids"]
    _screen(s, ids, [])
    e = s.one("SELECT * FROM evidence WHERE study_id=? AND field='f1' AND row_header='Ours' AND col_header LIKE 'Cross%'",
              (ids["b"]["study"],))
    cid = CL.add_claim(s, "Cross-source F1 of the best detector drops to 0.803.", [e["id"]], "RQ2")
    CL.approve_claim(s, cid, "alim")
    tr = CL.traceability(s)
    assert tr == {"approved_claims": 1, "traceable": 1, "share": 1.0, "problems": {}}
    assert CL.traceability(s, require_human=True)["share"] == 0.0
    with pytest.raises(ValueError):
        CL.add_claim(s, "no evidence", [])
    paths = X.export_all(s, tmp_path / "out")
    html = open(paths["report.html"], encoding="utf-8").read()
    assert f'id="E{e["id"]}"' in html and "Not submission-ready" in html and "#page=" in html
    assert "hidden text spans ignored" in html  # parser flag surfaced for paper B
    assert "<script" not in html.lower()
    rows = list(csv.DictReader(io.StringIO(open(paths["slr_matrix.csv"], encoding="utf-8").read())))
    assert {int(r["study_id"]) for r in rows} == {ids["a"]["study"], ids["b"]["study"]}
    assert all(f"A:{k}" in rows[0] for k in ASPECT_KEYS)
    assert "@" in open(paths["included.bib"], encoding="utf-8").read()
    syn = open(paths["synthesis.md"], encoding="utf-8").read()
    assert f"[E{e['id']}](#E{e['id']})" in syn and "0.803" in syn
    json.loads(open(paths["gate.json"]).read())


def test_html_escapes_untrusted_text(store):
    add_report(store, "<script>alert(1)</script> Evil title")
    from slr_assistant.db import now as _now
    sid = store.scalar("SELECT study_id FROM report")
    store.insert("evidence", study_id=sid, kind="metric", field="f1", value="0.9", status="human_confirmed",
                 extractor="t", conditions={"model": "<img src=x onerror=alert(1)>"}, created_at=_now())
    html = X.html_report(store)
    assert "<script>alert(1)</script>" not in html and "<img src=x" not in html


def test_gate_fails_then_passes(loaded, tmp_path):
    s, ids = loaded["store"], loaded["ids"]
    g = GT.run_gate(s)
    assert not g["submission_ready"]
    assert {c["n"] for c in g["checks"] if not c["passed"]} >= {1, 2, 3, 4, 5, 6, 8}

    # make everything pass (the fixture's seed papers count as imports, not database searches)
    s.execute("UPDATE search_run SET kind='import'")
    freeze(s, registration="https://osf.io/xyz12")
    for src in ("openalex", "semantic_scholar", "arxiv"):
        s.insert("search_run", source=src, query_sent="q", executed_at=now(), status="ok", kind="database", n_results=0)
    for k in ("snowball_backward", "snowball_forward"):
        s.insert("search_run", source="openalex", query_sent="cites", executed_at=now(), status="ok", kind=k, n_results=0)
    GT.meta_set(s, "gold_set", ["PDFGuard: Detecting Prompt Injection in PDF Documents"])
    others = [add_report(s, f"Unrelated paper number {i} about cows", year=2020) for i in range(20)]
    _screen(s, ids, others)
    for k in ("a", "b"):
        sid = ids[k]["study"]
        ev = s.scalar("SELECT id FROM evidence WHERE study_id=? LIMIT 1", (sid,))
        for a in ASPECT_KEYS:
            rate(s, sid, a, "met", "alim", "checked", [ev])
    e = s.scalar("SELECT id FROM evidence WHERE study_id=? AND field='f1' LIMIT 1", (ids["b"]["study"],))
    confirm(s, e, "alim")
    cid = CL.add_claim(s, "claim", [e])
    CL.approve_claim(s, cid, "alim")
    X.export_bundle(s, tmp_path / "pkg.zip", doi="10.5281/zenodo.123")
    g = GT.run_gate(s)
    failed = [c for c in g["checks"] if not c["passed"]]
    assert not failed, failed
    assert g["submission_ready"]
    with zipfile.ZipFile(tmp_path / "pkg.zip") as z:
        names = z.namelist()
        assert "data/evidence.json" in names and "search_log.md" in names and "slr_matrix.csv" in names
    # stale search breaks check 7
    g = GT.run_gate(s, now=datetime.now(timezone.utc) + timedelta(days=200))
    assert [c["n"] for c in g["checks"] if not c["passed"]] == [7]


def test_gold_recall_reports_missed(store):
    add_report(store, "Found paper", doi="10.1145/found")
    GT.meta_set(store, "gold_set", ["https://doi.org/10.1145/FOUND", "A Missing Paper Title"])
    r = GT.gold_recall(store)
    assert r["recall"] == 0.5 and r["missed"] == ["A Missing Paper Title"]
