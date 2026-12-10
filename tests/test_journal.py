import csv
import io
import xml.etree.ElementTree as ET
import zipfile

from slr_assistant.appraisal import rate
from slr_assistant.db import now
from slr_assistant.export import journal as J
from slr_assistant.screening import decide


def _include_all(s, ids):
    for v in ids.values():
        for rv in ("alim", "rina"):
            decide(s, v["report"], "include", rv)
        decide(s, v["report"], "include", "alim", stage="full_text")


def test_journal_exports(loaded, tmp_path):
    s, ids = loaded["store"], loaded["ids"]
    _include_all(s, ids)
    sid = ids["a"]["study"]
    ev = s.scalar("SELECT id FROM evidence WHERE study_id=? LIMIT 1", (sid,))
    rate(s, sid, "data_leakage", "not_met", "alim", "no near-duplicate control", [ev])
    rate(s, sid, "reproducibility", "met", "alim", "code released", [ev])
    s.insert("search_run", source="openalex", query_sent='("prompt injection") AND (pdf OR document)',
             executed_at=now(), status="ok", kind="database", n_results=42, params={"filter": "from_publication_date:2020"})

    paths = J.export_journal(s, tmp_path / "j")
    assert set(paths) >= {"prisma_2020_checklist.md", "characteristics.tex", "characteristics.docx",
                          "appraisal_traffic_light.svg", "search_appendix.md", "data_availability.txt"}

    checklist = open(paths["prisma_2020_checklist.md"], encoding="utf-8").read()
    assert checklist.count("\n| ") == len(J.PRISMA_2020) + 1  # header + one row per item
    assert "| 27 |" in checklist and "**author**" in checklist and "**supplied**" in checklist

    rows = list(csv.DictReader(io.StringIO(open(paths["characteristics.csv"], encoding="utf-8").read())))
    assert {int(r["study_id"]) for r in rows} == {v["study"] for v in ids.values()}
    a_row = next(r for r in rows if int(r["study_id"]) == sid)
    counts = [int(x.split()[0]) for x in a_row["appraisal"].split(" / ")]
    assert sum(counts) == 12 and counts[2] >= 1  # leakage rated high concern by a reviewer

    tex = open(paths["characteristics.tex"], encoding="utf-8").read()
    assert r"\begin{longtable}" in tex and r"\toprule" in tex and tex.count(r" \\") >= len(rows)

    with zipfile.ZipFile(paths["characteristics.docx"]) as z:
        doc = z.read("word/document.xml").decode()
        ET.fromstring(doc)
        assert "Characteristics of included studies" in doc and "<w:tbl>" in doc

    svg = open(paths["appraisal_traffic_light.svg"], encoding="utf-8").read()
    ET.fromstring(svg)
    assert "Data leakage" in svg and "high concern" in svg

    app = open(paths["search_appendix.md"], encoding="utf-8").read()
    assert "## openalex" in app and '("prompt injection") AND (pdf OR document)' in app and "42 results" in app

    da = open(paths["data_availability.txt"], encoding="utf-8").read()
    assert "SHA-256" in da and "[add DOI]" in da


def test_tex_escaping_and_empty_review(store, tmp_path):
    assert J._tex("F1 & 95% of R_1 {x} #2") == r"F1 \& 95\% of R\_1 \{x\} \#2"
    paths = J.export_journal(store, tmp_path / "empty")
    assert "No included studies yet" in open(paths["characteristics.tex"], encoding="utf-8").read()
    ET.fromstring(open(paths["appraisal_traffic_light.svg"], encoding="utf-8").read())


def test_data_availability_uses_bundle_doi(store):
    from slr_assistant.gate import meta_set

    meta_set(store, "data_package", {"path": "x.zip", "doi": "10.5281/zenodo.123"})
    assert "https://doi.org/10.5281/zenodo.123" in J.data_availability(store)
