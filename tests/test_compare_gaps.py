import pytest

from slr_assistant import compare as CMP
from slr_assistant import gaps as G
from slr_assistant.models import Comparability, GapClaim, ResultPassport
from slr_assistant.screening import decide


def P(**kw):
    base = dict(task="binary_classification", metric="f1", eval_unit="document", test_independence="internal",
                dataset="CrackedPDFs", dataset_version="v2", split_level="base_document", metric_definition="binary",
                threshold="0.5", split="test")
    base.update(kw)
    return ResultPassport(**base)


def test_compare_verdicts():
    assert CMP.compare(P(), P(model="x"))[0] == Comparability.DIRECT
    v, why = CMP.compare(P(), P(test_independence="cross_dataset"))
    assert v == Comparability.NARRATIVE and "test_independence differs" in why[0]
    v, why = CMP.compare(P(), P(task="pairwise_ranking", metric="pairwise_accuracy", eval_unit="pair"))
    assert v == Comparability.NARRATIVE and len(why) == 3
    v, why = CMP.compare(P(), P(threshold=None, split_level="variant"))
    assert v == Comparability.CONDITIONAL
    assert "split_level: base_document vs variant" in why and "threshold: 0.5 vs not reported" in why
    v, why = CMP.compare(P(), P(dataset="BIPIA"))
    assert v == Comparability.NARRATIVE
    v, why = CMP.compare(P(dataset=None), P())
    assert v == Comparability.CONDITIONAL and "dataset not reported for A" in why


def test_blocks_on_real_papers(loaded):
    s = loaded["store"]
    blocks = CMP.comparison_blocks(s)
    keys = [(b["key"]["task"], b["key"]["metric"], b["key"]["test_independence"]) for b in blocks]
    # classification F1 internal (A and B) share a block; cross-dataset F1 and pairwise accuracy are separate
    shared = [b for b in blocks if b["key"]["metric"] == "f1" and b["key"]["test_independence"] == "internal"
              and len(b["studies"]) == 2]
    assert shared, keys
    assert all(p["verdict"] in ("conditional", "direct") for p in shared[0]["pairs"])
    assert any(k == ("pairwise_ranking", "pairwise_accuracy", "internal") for k in keys)
    assert any(k[2] == "cross_dataset" for k in keys)
    for b in blocks:
        for p in b["pairs"]:
            assert s.get("evidence", p["a"])["study_id"] != s.get("evidence", p["b"])["study_id"]


def test_conflicts_with_explanations(store):
    from slr_assistant.registry import add_evidence

    s1, s2 = store.insert("study", label="1"), store.insert("study", label="2")
    for sid, val, ver in ((s1, 0.95, "v1"), (s2, 0.71, "v2")):
        add_evidence(store, study_id=sid, report_id=None, document_id=None, kind="metric", field="f1", value=val,
                     unit="fraction", extractor="t", status="human_confirmed",
                     conditions={"task": "binary_classification", "dataset": "BIPIA", "dataset_version": ver})
    c = CMP.conflicts(store)
    assert len(c) == 1 and c[0]["dataset"] == "bipia"
    assert any(x.startswith("dataset_version") for x in c[0]["explanations"])


def test_coverage_map(loaded):
    cov = CMP.coverage_map(loaded["store"])
    conds = {c["condition"] for c in cov["cells"]}
    assert {"internal", "cross_dataset"} <= conds
    assert {"eval_unit": "pair", "condition": "cross_dataset"} in cov["uncovered"]


def _include_all(s, ids):
    for v in ids.values():
        decide(s, v["report"], "include", "alim")


def test_gap_card_validation(loaded):
    s = loaded["store"]
    claim = GapClaim(population="benign scientific PDFs discussing prompt injection", condition="independent source",
                     comparator="existing PDF detectors", outcome="false positive rate")
    with pytest.raises(ValueError, match="min_experiment"):
        G.create_gap(s, 0, claim, " ", "x")
    with pytest.raises(ValueError, match="rq_index"):
        G.create_gap(s, 5, claim, "x", "y")


def test_gap_investigation_finds_counter_evidence_and_maps_opportunity(loaded):
    s, ids = loaded["store"], loaded["ids"]
    _include_all(s, ids)
    answered = G.create_gap(s, 1, GapClaim(
        population="benign scientific PDFs that discuss prompt injection", condition="independent source cross-dataset",
        comparator="PDF prompt-injection detectors", outcome="false positive rate"),
        "Evaluate FPR on 2,000 benign arXiv PDFs from a source not used in training; 16 GB GPU",
        "Closed if two independent studies report FPR on benign injection-discussing PDFs from an independent source")
    res = G.investigate(s, answered)
    hits = {c["study_id"] for c in res["counter_evidence"]}
    assert ids["b"]["study"] in hits  # the 0.19 FPR sentence in paper B answers it (partly or directly)
    assert res["nearest"] and res["nearest"][0]["study_id"] == ids["b"]["study"]
    assert res["feasibility"] > 0 and any("compute fits" in r for r in res["feasibility_reasons"])
    card = s.get("gap_card", answered)
    assert card["counter_evidence"] and card["search_coverage"]["included_reports"] == 3
    assert s.scalar("SELECT count(*) FROM dependency WHERE artifact='gap_card' AND artifact_id=?", (str(answered),)) >= 1

    open_gap = G.create_gap(s, 0, GapClaim(
        population="scanned historical PDF archives in Indonesian", condition="OCR text layer",
        comparator="layout-based detectors", outcome="recall"),
        "Build 500 scanned Indonesian PDFs with CrackedPDFs injection templates; 8 GB GPU", "Closed if any study reports recall on scanned non-English PDFs")
    r2 = G.investigate(s, open_gap)
    assert not [c for c in r2["counter_evidence"] if c["match"] == "direct"]
    assert r2["strength"] > res["strength"]
    assert any("dataset in hand: crackedpdfs" in x for x in r2["feasibility_reasons"])

    G.set_status(s, answered, "already_answered", "alim", "B reports FPR 0.19 cross-dataset")
    m = {o["gap_id"]: o for o in G.opportunity_map(s)}
    assert m[answered]["quadrant"] == "skip"
    assert m[open_gap]["quadrant"] in ("pursue_now", "quick_win")
    with pytest.raises(ValueError):
        G.set_status(s, open_gap, "maybe", "alim")


@pytest.mark.parametrize("st,fe,status,q", [(0.8, 0.8, "candidate", "pursue_now"), (0.8, 0.2, "candidate", "partner_or_fund"),
                                            (0.2, 0.9, "candidate", "quick_win"), (0.2, 0.1, "candidate", "skip"),
                                            (0.9, 0.9, "already_answered", "skip"), (None, None, "candidate", "not_investigated")])
def test_quadrant(st, fe, status, q):
    assert G.quadrant(st, fe, status) == q
