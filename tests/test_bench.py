import pytest

from slr_assistant import bench
from slr_assistant.bench import metadata_bench as MB
from slr_assistant.bench import screening_bench as SB


def test_auc_and_wss():
    assert SB._auc([0.9, 0.8, 0.1, 0.0], [True, True, False, False]) == 1.0
    assert SB._auc([0.1, 0.0, 0.9, 0.8], [True, True, False, False]) == 0.0
    assert SB._auc([0.5, 0.5], [True, False]) == 0.5
    assert SB._auc([0.3], [True]) is None
    m = SB.ranking_metrics([1.0, 0.9] + [0.1] * 18, [True, True] + [False] * 18)
    assert m["screened_for_95pct_recall"] == 2 and m["recall_at_10pct"] == 1.0
    assert m["wss_at_95"] == pytest.approx(18 / 20 - 0.05, abs=1e-3)


def test_metadata_score_and_summary():
    ref = {"set": "x", "title": "A Study of Things", "authors": ["Ada Lovelace", "B"], "year": 2023,
           "doi": "10.1234/abc", "venue": "PLOS ONE"}
    got = {"title": "A study of things", "authors": ["Ada Lovelace"], "year": 2023, "doi": "https://doi.org/10.1234/ABC",
           "venue": "PLoS ONE"}
    sc = MB.score(ref, got)
    assert sc == {"title": True, "first_author": True, "year": True, "doi": True, "venue": True}
    assert MB.score({**ref, "venue": None}, {**got, "year": 2022})["venue"] is None
    summ = MB.summarise([{"set": "x", "offline": sc}, {"set": "x", "offline": {**sc, "year": False}}], "offline")
    assert summ["all"]["fields"]["year"] == {"correct": 1, "n": 2, "accuracy": 0.5}
    md = bench.metadata_markdown({"n_papers": 2, "offline": summ})
    assert "| x | 2 |" in md and "50.0 % (1/2)" in md


def test_screening_benchmark_offline(monkeypatch, tmp_path):
    on = [f"Prompt injection detection in PDF documents, method {i}" for i in range(5)]
    off = [f"Crop yield forecasting with satellite images, region {i}" for i in range(25)]
    recs = [{"openalex_id": f"W{i}", "title": t, "abstract": t + ". We evaluate on a benchmark.", "year": 2022,
             "label": i < 5} for i, t in enumerate(on + off)]
    monkeypatch.setattr(SB, "load_synergy", lambda name: ("Prompt injection detection in PDF documents", recs))
    res = SB.run(("fake",), backend=None, workdir=tmp_path)
    p = res["reviews"][0]
    assert p["n"] == 30 and p["n_included"] == 5 and p["auc"] > 0.9
    assert p["suggestion_recall"] == 1.0  # no relevant record is suggested for exclusion
    assert "| fake | 30 | 5 |" in bench.screening_markdown(res)


def test_nearest_prior_matches_brute_force():
    from slr_assistant.ranking import _nearest_prior
    from slr_assistant.text import cosine, tfidf_vectors, tokens

    titles = ["prompt injection pdf detection", "pdf prompt attacks", "crop yield satellites", "satellite crop maps",
              "injection attacks on documents", "unrelated cooking recipes"]
    reports = [{"study_id": i, "year": 2020 + i % 3} for i in range(len(titles))]
    vecs = tfidf_vectors([tokens(t) for t in titles])
    for exact in (600, 0):  # exact search, and the pruned index used for big corpora
        got = _nearest_prior(reports, vecs, exact_up_to=exact)
        for i, r in enumerate(reports):
            cands = [(cosine(vecs[i], vecs[j]), j) for j, o in enumerate(reports)
                     if j != i and o["year"] <= r["year"]]
            best = max((c for c in cands if c[0] > 0), default=(0.0, None), key=lambda c: (c[0], -c[1]))
            assert got[i][0] == pytest.approx(best[0]) and got[i][1] == best[1]
