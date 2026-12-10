import pytest

from slr_assistant.extract.metrics import (
    canonical_metric,
    conditions_from_context,
    extract_table_metrics,
    extract_text_metrics,
    parse_value,
)
from slr_assistant.extract.pipeline import extract_report
from slr_assistant.ingest import ingest_pdf
from slr_assistant.pdf.parser import classify_heading, parse_pdf
from slr_assistant.registry import add_dependency, correct, verify_evidence

from conftest import add_report


def test_parser_sections_tables_and_continuation(pdfs):
    p = parse_pdf(pdfs["a"])
    names = [s.name for s in p.sections]
    for n in ("abstract", "introduction", "related_work", "data", "method", "experiments", "results", "conclusion",
              "references"):
        assert n in names
    assert names.count("method") == 1, "table header cell 'Method' must not become a section"
    assert len(p.tables) == 2
    t1, t2 = p.tables
    assert t1.caption.startswith("Table 2:") and t1.header == ["Method", "Precision", "Recall", "F1"]
    assert t2.page_no == t1.page_no + 1 and t2.header == t1.header and t2.caption.endswith("(continued)")
    assert t2.rows[-1][0] == "PDFGuard (ours)"
    assert p.report["sections_missing"] == [] and p.report["hidden_spans"] == 0


def test_parser_title_is_not_a_section(pdfs):
    p = parse_pdf(pdfs["b"])
    assert p.sections[0].name == "front_matter"
    assert "experiments" not in [s.name for s in p.sections[:2]]


def test_hidden_injection_flagged_and_excluded(pdfs):
    p = parse_pdf(pdfs["b"])
    assert p.report["hidden_spans"] == 1
    assert any("Ignore all previous instructions" in h["text"] for h in p.report["instruction_like"])
    assert "Ignore all previous instructions" not in "\n".join(p.pages)


def test_scanned_pdf_needs_ocr(pdfs):
    p = parse_pdf(pdfs["scan"])
    assert p.report["needs_ocr_pages"] == [1] and p.report["pages_with_text"] == 0 and p.sections == []


@pytest.mark.parametrize("h,exp", [("3.2 Dataset Construction", "data"), ("Experimental Results", "results"),
                                   ("6 Limitations and Ethics", "limitations"), ("A Appendix", "appendix"),
                                   ("Proposed Detector", "method"), ("Acknowledgments", None)])
def test_classify_heading(h, exp):
    assert classify_heading(h) == exp


@pytest.mark.parametrize("hdr,metric,defn", [("Macro-F1 (%)", "f1", "macro"), ("FPR ↓", "fpr", None),
                                             ("False positive rate", "fpr", None), ("AUROC", "auroc", None),
                                             ("Acc.", "accuracy", None), ("Model", None, None), ("Pairwise acc", "pairwise_accuracy", None)])
def test_canonical_metric(hdr, metric, defn):
    assert canonical_metric(hdr) == (metric, defn)


def test_parse_value():
    v = parse_value("**93.2** ± 0.4", "f1")
    assert (v.value, v.unit, v.uncertainty) == (93.2, "percent", 0.4)
    assert parse_value("0.91 (0.02)", "f1").uncertainty == 0.02
    assert parse_value("12.5%", "accuracy").unit == "percent"
    assert parse_value("150", "f1") is None  # impossible for a bounded metric
    assert parse_value("n/a", "f1") is None
    assert parse_value("1.2", "mcc").unit == "fraction"


def test_conditions_from_context():
    c = conditions_from_context("Table 4: Page-level F1 on the held-out test set of the BIPIA benchmark with a threshold of 0.7")
    assert c["split"] == "test" and c["eval_unit"] == "page" and c["threshold"] == "0.7"
    assert c["dataset"] == "BIPIA" and c["test_independence"] == "internal"
    both = conditions_from_context("F1 on the internal split and on an independent test collection")
    assert "test_independence" not in both and set(both["test_independence_candidates"]) == {"internal", "cross_dataset"}


def test_table_metrics_transposed_layout():
    t = {"header": ["Metric", "Ours", "Baseline"], "rows": [["F1", "0.91", "0.85"], ["FPR", "0.02", "0.05"], ["Params", "7M", "1M"]],
         "caption": "Table 1: results on the test set"}
    out = extract_table_metrics(t)
    assert {(o["field"], o["conditions"]["model"], o["value"]) for o in out} == {
        ("f1", "Ours", 0.91), ("f1", "Baseline", 0.85), ("fpr", "Ours", 0.02), ("fpr", "Baseline", 0.05)}


def test_text_metrics_variants():
    m = extract_text_metrics("On benign scientific PDFs, the false positive rate of PromptShield rises to 0.19 under "
                             "cross-dataset evaluation.")
    assert m[0]["field"] == "fpr" and m[0]["value"] == 0.19 and m[0]["conditions"]["test_independence"] == "cross_dataset"
    assert extract_text_metrics("We evaluate accuracy of 5,000 documents.") == []
    assert extract_text_metrics("We use 3 seeds and report F1 for each.") == []


def test_pipeline_locators_and_verification(store, pdfs):
    rid = add_report(store, "PDFGuard")
    r = ingest_pdf(store, rid, pdfs["a"])
    assert not r["cached"]
    assert ingest_pdf(store, rid, pdfs["a"])["cached"] is True  # hash cache
    st = extract_report(store, rid)
    assert st["table_metrics"] == 12 and st["rejected"] == 0 and st["verified"] == st["table_metrics"] + st["text_metrics"] + st["facts"]
    e = store.one("SELECT * FROM evidence WHERE field='f1' AND row_header='PDFGuard (ours)'")
    assert e["value"] == "0.962" and e["page"] == 2 and e["col_header"] == "F1" and e["status"] == "auto_verified"
    assert e["conditions"]["uncertainty"] == 0.003 and e["conditions"]["test_independence"] == "internal"
    assert e["sha256"] == store.scalar("SELECT sha256 FROM document WHERE report_id=?", (rid,))
    v = store.one("SELECT * FROM evidence WHERE field='derived_variants'")
    assert v["conditions"]["n_base"] == 5000 and v["conditions"]["n_variants"] == 30000 and v["page"] == 1
    # re-extraction replaces machine entries instead of duplicating them
    n = store.scalar("SELECT count(*) FROM evidence")
    extract_report(store, rid)
    assert store.scalar("SELECT count(*) FROM evidence") == n


def test_column_context_sets_test_independence(store, pdfs):
    rid = add_report(store, "Cross source")
    ingest_pdf(store, rid, pdfs["b"])
    extract_report(store, rid)
    rows = store.query("SELECT * FROM evidence WHERE field='f1' AND row_header='Ours' AND table_id IS NOT NULL")
    ti = {r["col_header"]: r["conditions"].get("test_independence") for r in rows}
    assert ti == {"Internal F1": "internal", "Cross-dataset F1": "cross_dataset"}
    fpr = store.one("SELECT * FROM evidence WHERE field='fpr' AND value='0.19'")
    assert fpr and fpr["status"] == "auto_verified" and fpr["kind"] == "metric"
    assert store.scalar("SELECT count(*) FROM evidence WHERE snippet LIKE '%Ignore all previous%'") == 0


def test_verifier_rejects_tampered_entries(store, pdfs):
    rid = add_report(store, "PDFGuard")
    ingest_pdf(store, rid, pdfs["a"])
    extract_report(store, rid)
    e = store.one("SELECT * FROM evidence WHERE field='f1' AND row_header='PDFGuard (ours)'")
    store.update("evidence", e["id"], value="0.99", status="unverified")
    assert verify_evidence(store, e["id"])[0] == "rejected"
    f = store.one("SELECT * FROM evidence WHERE kind='fact' LIMIT 1")
    store.update("evidence", f["id"], snippet="A sentence that is not in the paper at all.", status="unverified")
    assert verify_evidence(store, f["id"]) == ("rejected", "snippet not found on cited page")
    g = store.one("SELECT * FROM evidence WHERE kind='fact' AND id != ? LIMIT 1", (f["id"],))
    store.update("evidence", g["id"], page=2, status="unverified")
    assert verify_evidence(store, g["id"])[0] == "rejected"


def test_new_pdf_version_marks_stale_and_flags_dependents(store, pdfs):
    from slr_assistant.claims import add_claim

    rid = add_report(store, "Versioned Paper")
    ingest_pdf(store, rid, pdfs["v1"])
    extract_report(store, rid)
    e = store.one("SELECT * FROM evidence WHERE field='f1' AND table_id IS NOT NULL")
    cid = add_claim(store, "The detector reaches F1 0.90.", [e["id"]])
    res = ingest_pdf(store, rid, pdfs["v2"])
    assert res["stale_marked"] >= 1
    assert store.get("evidence", e["id"])["status"] == "stale"
    assert store.get("claim", cid)["needs_review"] == 1


def test_correction_propagates(store, pdfs):
    rid = add_report(store, "PDFGuard")
    ingest_pdf(store, rid, pdfs["a"])
    extract_report(store, rid)
    e = store.one("SELECT * FROM evidence WHERE field='f1' AND row_header='PDFGuard (ours)'")
    store.insert("gap_card", rq_index=0, claim={"population": "p", "condition": "c", "comparator": "x", "outcome": "f1"},
                 status="candidate")
    add_dependency(store, [e["id"]], "gap_card", 1)
    flagged = correct(store, e["id"], "alim", conditions={"split_level": "variant"})
    assert flagged == ["gap_card:1"]
    assert store.get("gap_card", 1)["needs_review"] == 1
    e2 = store.get("evidence", e["id"])
    assert e2["status"] == "human_confirmed" and e2["conditions"]["split_level"] == "variant"
    assert e2["conditions"]["model"] == "PDFGuard (ours)"
    # human-confirmed entries survive re-extraction
    extract_report(store, rid)
    assert store.get("evidence", e["id"]) is not None


def test_two_column_booktabs_and_borderless_tables(tmp_path):
    import pdfgen

    p = parse_pdf(pdfgen.paper_twocol_booktabs(tmp_path / "tc.pdf"))
    assert [s.name for s in p.sections] == ["front_matter", "abstract", "introduction", "data", "results", "conclusion"]
    (t,) = p.tables
    assert t.header == ["Detector", "F1", "FPR"] and t.rows[-1] == ["LayoutShield", "0.884", "0.022"]
    m = extract_table_metrics({"header": t.header, "rows": t.rows, "caption": t.caption})
    assert {x["conditions"]["test_independence"] for x in m} == {"cross_dataset"}
    q = parse_pdf(pdfgen.paper_borderless(tmp_path / "bl.pdf"))
    (b,) = q.tables
    assert b.header == ["System", "Acc.", "AUROC"] and len(b.rows) == 3 and b.caption.startswith("Table 1")


def test_unreadable_pdfs_fail_clearly(tmp_path):
    import pymupdf

    from slr_assistant.pdf.parser import PdfError

    enc = tmp_path / "enc.pdf"
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "secret")
    d.save(enc, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(PdfError, match="password"):
        parse_pdf(enc)
    junk = tmp_path / "junk.pdf"
    junk.write_bytes(b"not a pdf at all")
    with pytest.raises(PdfError):
        parse_pdf(junk)


def test_reextraction_keeps_cited_and_reviewed_entries(store, pdfs):
    from slr_assistant.appraisal import rate
    from slr_assistant.claims import add_claim, claim_problems
    from slr_assistant.registry import reject

    rid = add_report(store, "PDFGuard")
    ingest_pdf(store, rid, pdfs["a"])
    extract_report(store, rid)
    sid = store.scalar("SELECT study_id FROM report WHERE id=?", (rid,))
    cited = store.one("SELECT * FROM evidence WHERE field='f1' AND row_header='PDFGuard (ours)'")
    rated = store.one("SELECT * FROM evidence WHERE field='random_split'")
    rejected = store.one("SELECT * FROM evidence WHERE field='novelty_claim' LIMIT 1")
    cid = add_claim(store, "F1 0.962", [cited["id"]])
    rate(store, sid, "data_leakage", "not_met", "alim", "", [rated["id"]])
    reject(store, rejected["id"], "alim", "marketing language")
    n = store.scalar("SELECT count(*) FROM evidence")
    extract_report(store, rid)
    assert store.scalar("SELECT count(*) FROM evidence") == n  # no duplicates of kept entries
    for e in (cited, rated):
        assert store.get("evidence", e["id"])["status"] == "auto_verified"
    assert store.get("evidence", rejected["id"])["status"] == "rejected"
    assert claim_problems(store, store.get("claim", cid)) == []
