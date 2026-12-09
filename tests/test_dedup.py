from slr_assistant.db import now
from slr_assistant.dedup import dedup, reconcile, resolve_candidate


def _run(store, source="openalex", kind="database"):
    return store.insert("search_run", source=source, query_sent="q", executed_at=now(), status="ok", kind=kind)


def _rec(store, run, **kw):
    base = dict(source="t", title="Prompt Injection Detection in PDF Documents", authors=["Jane Doe"], year=2024)
    base.update(kw)
    return store.insert("record", search_run_id=run, **base)


def test_identifier_matches_and_reconcile(store):
    r1, r2 = _run(store), _run(store, "semantic_scholar")
    _rec(store, r1, doi="10.1/abc")
    _rec(store, r2, doi="10.1/abc", title="Prompt injection detection in PDF documents.", abstract="filled later")
    _rec(store, r1, arxiv_id="2401.00001", title="Another paper on hidden text", pub_type="preprint")
    _rec(store, r2, arxiv_id="2401.00001", title="Another Paper on Hidden Text", pub_type="preprint")
    stats = dedup(store)
    assert stats["new_reports"] == 2 and stats["attached"] == 2
    c = reconcile(store)
    assert c == {"records": 4, "records_unassigned": 0, "reports": 2, "studies": 2, "duplicates_removed": 2,
                 "pending_merge_candidates": 0}
    rep = store.one("SELECT * FROM report WHERE doi='10.1/abc'")
    assert rep["abstract"] == "filled later"  # enriched from the second record


def test_preprint_and_published_are_two_reports_one_study(store):
    r = _run(store)
    _rec(store, r, arxiv_id="2302.12173", doi="10.48550/arxiv.2302.12173", pub_type="preprint", year=2023)
    dedup(store)
    # published version that names its preprint
    _rec(store, _run(store, "semantic_scholar"), arxiv_id="2302.12173", doi="10.1145/3605764.3623985",
         pub_type="conference", year=2023, venue="AISec")
    stats = dedup(store)
    assert stats["study_links"] == 1
    reps = store.query("SELECT * FROM report ORDER BY id")
    assert len(reps) == 2 and reps[0]["study_id"] == reps[1]["study_id"]
    assert {r["pub_type"] for r in reps} == {"preprint", "conference"}
    assert reps[0]["doi"] == "10.48550/arxiv.2302.12173"  # preprint never takes the journal DOI


def test_fuzzy_auto_merge_and_human_candidate(store):
    r = _run(store)
    _rec(store, r, title="Detecting Hidden Prompt Injection in Scientific PDF Documents", pub_type="preprint",
         arxiv_id="2405.11111", authors=["Jane Doe"], year=2024)
    _rec(store, r, title="Detecting Hidden Prompt Injections in Scientific PDF Documents", pub_type="journal",
         doi="10.9/xyz", authors=["Doe, Jane"], year=2025)
    _rec(store, r, title="Detecting Hidden Prompt Injection in Scanned PDF Documents", pub_type="journal",
         doi="10.9/other", authors=["Someone Else"], year=2025)
    stats = dedup(store)
    assert stats["new_reports"] == 3
    reps = store.query("SELECT * FROM report ORDER BY id")
    assert reps[0]["study_id"] == reps[1]["study_id"]  # same first author, near-identical title: auto-linked
    assert reps[2]["study_id"] != reps[0]["study_id"]
    cands = store.query("SELECT * FROM merge_candidate WHERE status='pending'")
    assert cands and all("first author differs" in c["reason"] for c in cands)
    resolve_candidate(store, cands[0]["id"], accept=False, actor="alim")
    assert store.get("merge_candidate", cands[0]["id"])["status"] == "rejected"
    try:
        resolve_candidate(store, cands[0]["id"], accept=True, actor="alim")
        raise AssertionError("should refuse a resolved candidate")
    except ValueError:
        pass


def test_accepting_candidate_merges_studies_and_moves_evidence(store):
    r = _run(store)
    _rec(store, r, title="Layout-aware detection of injected instructions in PDF", doi="10.1/a", authors=["A One"])
    _rec(store, r, title="Layout aware detection of injected instruction in PDFs", doi="10.1/b", authors=["B Two"])
    dedup(store)
    c = store.one("SELECT * FROM merge_candidate")
    a, b = store.get("report", c["report_a"]), store.get("report", c["report_b"])
    store.insert("evidence", study_id=b["study_id"], report_id=b["id"], kind="fact", field="x", extractor="t")
    resolve_candidate(store, c["id"], accept=True, actor="alim")
    assert store.scalar("SELECT count(DISTINCT study_id) FROM report") == 1
    assert store.scalar("SELECT study_id FROM evidence") == a["study_id"]
    assert reconcile(store)["studies"] == 1


def test_incremental_runs_do_not_duplicate(store):
    r = _run(store)
    _rec(store, r, doi="10.1/abc")
    dedup(store)
    _rec(store, _run(store), doi="10.1/ABC".lower())
    dedup(store)
    dedup(store)
    assert reconcile(store)["reports"] == 1
