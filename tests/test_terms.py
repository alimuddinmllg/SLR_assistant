"""Search-term expansion: variants, thesaurus, mining, validation policy, live run (mocked), CLI."""

import json
from urllib.parse import quote

import httpx
import pytest
import respx
from typer.testing import CliRunner

from slr_assistant.cli import app
from slr_assistant.gate import meta_set
from slr_assistant.llm.backend import StaticBackend
from slr_assistant.models import Protocol
from slr_assistant.protocol import boolean_query, current_protocol, freeze, split_blocks
from slr_assistant.search import connectors as C
from slr_assistant.search.run import run_database_search, run_semantic_search, run_similar
from slr_assistant.terms import lexical as L
from slr_assistant.terms import mining as M
from slr_assistant.terms import validate as V
from slr_assistant.terms.expand import add_manual, apply, decide, expand, strategy_report
from slr_assistant.terms.lint import lint

from conftest import PROTOCOL
from test_search import client

# ------------------------------------------------------------------------------ lexical

def test_spelling_compound_and_acronym_variants():
    v = dict(L.lexical_variants("defence"))
    assert v == {"defense": "spelling"}
    assert ("sanitisation", "spelling") in L.lexical_variants("sanitization")
    assert L.lexical_variants("noise") == []  # -ise whitelist: 'noise' is not 'noize'
    assert ("data set", "compound") in L.lexical_variants("dataset")
    assert ("large language model", "acronym_expansion") in L.lexical_variants("LLM")
    assert ("LLM", "acronym") in L.lexical_variants("large language model")
    assert ("ML", "acronym") not in L.lexical_variants("machine learning")  # too short to search alone


def test_phrase_matching_and_redundancy():
    assert L.contains_phrase(L.norm("Indirect Prompt-Injections in PDFs"), "prompt injection")
    assert L.contains_phrase(L.norm("prompting injected text"), "prompt injection")  # stemmed, like OpenAlex
    assert not L.contains_phrase(L.norm("prompt for code injection"), "prompt injection")
    assert L.covered_by("indirect prompt injection", ["prompt injection", "PDF"]) == "prompt injection"
    assert L.covered_by("prompt injection", ["indirect prompt injection"]) is None


def test_thesaurus_lookup_and_extension(tmp_path):
    rels = {(c, r) for c, r, _ in L.thesaurus_matches("prompt injection", L.builtin_thesaurus())}
    assert ("goal hijacking", "synonym") in rels and ("indirect prompt injection", "narrower") in rels
    assert ("jailbreak", "related") in rels and ("LLM security", "broader") in rels
    extra = tmp_path / "t.json"
    extra.write_text(json.dumps({"concepts": [{"concept": "prompt injection", "synonyms": ["PI attack"]}]}))
    assert ("PI attack", "synonym") in {(c, r) for c, r, _ in L.thesaurus_matches("prompt injection",
                                                                                L.load_thesaurus(extra))}


# ------------------------------------------------------------------------------ mining

def _docs():
    docs = [M.Doc(f"h{i}", f"Detecting prompt injection in PDF documents, case {i}",
                  "Prompt injection hidden in PDF files is detected with a guard model.", weight=1.0) for i in range(6)]
    docs += [M.Doc(f"m{i}", f"Goal hijacking: hidden instructions in PDF files, variant {i}",
                   "We study goal hijacking where hidden instructions embedded in a PDF document steer the assistant. "
                   "Our detection classifier flags goal hijacking.", keywords=["Goal hijacking"], weight=1.0)
             for i in range(4)]
    return docs


def test_mining_finds_substitute_terms_for_the_missing_block():
    blocks = [["prompt injection"], ["PDF", "document"], ["detection", "detector"]]
    got = M.mine(blocks, _docs(), top_k=10)
    terms = [c["term"] for c in got if c["block"] == 0]
    assert "goal hijacking" in terms and "hidden instructions" in terms
    assert all(c["block"] == 0 for c in got)  # the other blocks are matched by every document
    gh = next(c for c in got if c["term"] == "goal hijacking")
    assert gh["n_docs"] == 4 and gh["ratio"] > 2 and gh["examples"]
    assert not any(c["term"] in ("pdf", "prompt", "injection") for c in got)  # searched terms and fragments


def test_acronym_definitions():
    defs = M.acronym_definitions("We study indirect prompt injection (IPI) on large language models (LLMs).")
    assert ("indirect prompt injection", "IPI") in defs and ("large language models", "LLMs") in defs
    assert M.acronym_definitions("results (Table 2)") == []


# ------------------------------------------------------------------------------ queries

def test_split_blocks_fits_limit_and_preserves_terms():
    blocks = [[f"term number {i}" for i in range(40)], ["PDF", "document"]]
    parts = split_blocks(blocks, boolean_query, 600)
    assert len(parts) > 1 and all(len(quote(boolean_query(p))) <= 600 for p in parts)
    assert sorted(t for p in parts for t in p[0]) == sorted(blocks[0])
    assert all(p[1] == blocks[1] for p in parts)


def test_new_hits_query_and_policy():
    q = V.new_hits_query([["prompt injection", "IPI"], ["PDF"]], 0, "goal hijacking")
    assert q == '("goal hijacking" AND PDF) NOT ("prompt injection" OR IPI)'
    pol = V.Policy()
    ok = {"new_hits": 40, "base_count": 100, "on_topic": 0.9}
    assert pol.decide("synonym", ok)[0] == "accepted"
    assert pol.decide("related", {**ok, "on_topic": 0.7})[0] == "rejected"  # loose terms need 0.75
    assert pol.decide("synonym", {**ok, "on_topic": 0.7})[0] == "accepted"
    assert pol.decide("mined", {**ok, "new_hits": 5000})[1].startswith("too broad")
    assert pol.decide("narrower", {**ok, "new_hits": 0})[0] == "rejected"
    assert pol.decide("broader", ok)[0] == "rejected"
    assert pol.decide("spelling", None)[0] == "accepted"
    assert pol.decide("mined", None)[0] == "proposed"


def test_lint_flags_missing_variants_single_terms_and_gold():
    p = Protocol(**{**PROTOCOL, "search_terms": [["prompt injection", "indirect prompt injection"], ["PDF"],
                                                 ["defence", "detection"]]})
    issues = lint(p, None)
    text = " | ".join(i["issue"] for i in issues)
    assert "'indirect prompt injection' is redundant" in text
    assert "'defence': variant(s) not searched: defense" in text
    assert "block 1 has 1 term(s)" in text
    assert "no known-relevant papers" in text


# ------------------------------------------------------------------------------ connectors

@respx.mock
def test_openalex_semantic_key_not_logged_and_page_size(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-key")
    route = respx.get("https://api.openalex.org/works").mock(return_value=httpx.Response(200, json={
        "results": [{"id": "https://openalex.org/W7", "display_name": "Goal hijacking in PDFs", "relevance_score": 0.8}],
        "meta": {"count": 1}}))
    res = C.search_openalex_semantic(client(), "prompt injection hidden in PDF documents", 2022, 2026)
    sent = route.calls[0].request.url.params
    assert sent["search.semantic"].startswith("prompt injection") and sent["api_key"] == "secret-key"
    assert sent["filter"] == "publication_year:2022-2026"  # date filters are refused with semantic search
    assert "secret-key" not in res.request_url and "api_key" not in res.params
    assert res.records[0]["raw"]["relevance_score"] == 0.8
    C.search_openalex(client(), "x", max_results=500)
    assert route.calls[-1].request.url.params["per_page"] == "100"


@respx.mock
def test_s2_similar_posts_seed_ids():
    route = respx.post("https://api.semanticscholar.org/recommendations/v1/papers/").mock(
        return_value=httpx.Response(200, json={"recommendedPapers": [
            {"paperId": "z", "title": "Hidden instruction attacks on assistants", "externalIds": {"DOI": "10.1234/z"}}]}))
    res = C.search_s2_similar(client(), ["DOI:10.1234/a"], ["DOI:10.1234/bad"], 50)
    body = json.loads(route.calls[0].request.content)
    assert body == {"positivePaperIds": ["DOI:10.1234/a"], "negativePaperIds": ["DOI:10.1234/bad"]}
    assert res.records[0]["doi"] == "10.1234/z"
    with pytest.raises(ValueError):
        C.search_s2_similar(client(), [], None)


@respx.mock
def test_long_query_is_split_into_logged_parts(store):
    from slr_assistant.protocol import save_protocol

    proto = current_protocol(store)
    save_protocol(store, proto.model_copy(update={"search_terms": [[f"synonym phrase {i}" for i in range(400)], ["PDF"]]}))
    respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(200, json={"results": [], "meta": {"next_cursor": None}}))
    res = run_database_search(store, "openalex", client=client())
    assert res["parts"] > 1
    runs = store.query("SELECT params FROM search_run WHERE source='openalex'")
    assert len(runs) == res["parts"] and runs[0]["params"]["part"] == f"1/{res['parts']}"


@respx.mock
def test_semantic_and_similar_runs_are_logged(store):
    meta_set(store, "gold_set", ["10.1234/seed"])
    respx.get("https://api.openalex.org/works").mock(return_value=httpx.Response(200, json={
        "results": [{"id": "https://openalex.org/W8", "display_name": "Semantic hit"}], "meta": {"count": 1}}))
    respx.post("https://api.semanticscholar.org/recommendations/v1/papers/").mock(
        return_value=httpx.Response(200, json={"recommendedPapers": [{"paperId": "q", "title": "Similar hit"}]}))
    sem = run_semantic_search(store, client=client())
    sim = run_similar(store, client=client())
    assert sem["n"] == 2 and sim["n"] == 1 and sim["seeds"] == 1  # one run per research question
    kinds = {r["kind"] for r in store.query("SELECT kind FROM search_run")}
    assert kinds == {"semantic", "similar"}


# ------------------------------------------------------------------------------ expansion runs

def test_offline_expand_accepts_safe_terms_and_applies(store):
    res = expand(store, online=False)
    assert res["accepted"] > 0 and res["applied"]["version"] == 2
    blocks = current_protocol(store).search_terms
    assert "goal hijacking" in blocks[0]  # thesaurus synonym of prompt injection
    assert "jailbreak" not in blocks[0]  # related: needs validation, stays proposed
    assert "PDF document" not in blocks[1]  # covered by 'PDF': adds nothing
    assert "detectors" not in blocks[2]  # plural: matched by stemming already
    proposed = store.query("SELECT term FROM term_candidate WHERE status='proposed'")
    assert "jailbreak" in {r["term"] for r in proposed}
    md = strategy_report(store)
    assert "| 0 | goal hijacking | synonym | thesaurus |" in md and "## Proposed" in md


def test_manual_review_then_apply_on_frozen_protocol_is_a_deviation(store):
    expand(store, online=False, auto_apply=False)
    freeze(store, "https://osf.io/x")
    jb = store.scalar("SELECT id FROM term_candidate WHERE term='jailbreak' AND block=0")
    decide(store, jb, "accepted", "alim", "jailbreak papers also cover document attacks")
    add_manual(store, 1, "scientific paper", "alim")
    with pytest.raises(Exception, match="frozen"):
        apply(store)
    out = apply(store, note="expanded synonyms after pilot")
    assert out["added"] >= 2
    assert store.scalar("SELECT count(*) FROM deviation") == 1
    assert "scientific paper" in current_protocol(store).search_terms[1]


def _oa_router(request):
    """Fake OpenAlex: seeds, citing papers, semantic search, pilot query and validation probes."""
    p = request.url.params
    near_miss = [{"id": f"https://openalex.org/WM{i}", "doi": f"https://doi.org/10.9999/m{i}",
                  "display_name": f"Goal hijacking with hidden instructions in PDF documents {i}",
                  "abstract_inverted_index": {w: [k] for k, w in enumerate(
                      ["goal", "hijacking", "through", "hidden", "instructions", "in", "uploaded", "PDF", "files", "evades", "detection"])},
                  "keywords": [{"display_name": "Goal hijacking"}]} for i in range(5)]
    hits = [{"id": f"https://openalex.org/WH{i}", "doi": f"https://doi.org/10.9999/h{i}",
             "display_name": f"Prompt injection detection for PDF documents {i}",
             "abstract_inverted_index": {w: [k] for k, w in enumerate(
                 ["prompt", "injection", "detection", "in", "PDF", "documents", "with", "a", "detector"])}} for i in range(5)]
    f = p.get("filter", "")
    if "doi:10.9999/seed" in f and "search" not in p:
        return httpx.Response(200, json={"results": [{**near_miss[0], "id": "https://openalex.org/WS",
                                                      "doi": "https://doi.org/10.9999/seed"}], "meta": {"count": 1}})
    if "cites:" in f or "search.semantic" in p:
        return httpx.Response(200, json={"results": near_miss + hits, "meta": {"count": 10, "next_cursor": None}})
    q = p.get("search", "")
    if "doi:10.9999/seed" in f:  # gold recall probe: only the expanded query finds the seed
        found = [{"doi": "https://doi.org/10.9999/seed"}] if "goal hijacking" in q else []
        return httpx.Response(200, json={"results": found, "meta": {"count": len(found)}})
    if q.startswith('("goal hijacking"'):
        return httpx.Response(200, json={"results": near_miss, "meta": {"count": 37}})
    if " NOT " in q:
        return httpx.Response(200, json={"results": [{"display_name": "Crop yield estimation with satellites"}],
                                         "meta": {"count": 90000}})
    return httpx.Response(200, json={"results": hits, "meta": {"count": 120, "next_cursor": None}})


@respx.mock
def test_online_expand_mines_validates_measures_recall_and_uses_model(store):
    meta_set(store, "gold_set", ["10.9999/seed"])
    respx.get("https://api.openalex.org/works").mock(side_effect=_oa_router)

    def model(system, user):
        if "mined from abstracts" in user:
            return {"labels": [{"id": 0, "relation": "synonym"}]}
        return {"terms": [{"block": 0, "term": "instruction hijacking attack", "relation": "synonym", "why": "jargon"},
                          {"block": 9, "term": "bad block", "relation": "synonym"}]}

    backend = StaticBackend(model, name="ollama:test")
    res = expand(store, client=client(), backend=backend, max_checks=200)
    assert res["base_count"] == 120
    row = store.one("SELECT * FROM term_candidate WHERE term='goal hijacking' AND block=0")
    assert row["status"] == "accepted" and row["checks"]["new_hits"] == 37
    assert {o["source"] for o in row["origins"]} >= {"thesaurus", "mined"}
    broad = store.one("SELECT * FROM term_candidate WHERE term='jailbreak' AND block=0")
    assert broad["status"] == "rejected" and "too broad" in broad["reason"]
    llm_row = store.one("SELECT * FROM term_candidate WHERE term='instruction hijacking attack'")
    assert llm_row["origins"][0]["source"] == "llm"
    assert store.scalar("SELECT count(*) FROM term_candidate WHERE term='bad block'") == 0
    rec = res["applied"]["gold_recall"]
    assert rec["before"]["recall"] == 0.0 and rec["after"]["recall"] == 1.0
    assert store.scalar("SELECT count(*) FROM ai_use WHERE stage='search strategy'") == 1
    stats = store.one("SELECT stats FROM term_run")["stats"]
    assert stats["corpus"]["seed"] == 1 and stats["corpus"]["citing_seeds"] == 10


@respx.mock
def test_expand_survives_network_failure(store):
    respx.get("https://api.openalex.org/works").mock(return_value=httpx.Response(403, text="forbidden"))
    res = expand(store, client=client())
    assert res["accepted"] > 0  # lexical + thesaurus synonyms still accepted, unvalidated
    stats = store.one("SELECT stats FROM term_run")["stats"]
    assert "failed" in stats["corpus"]["pilot_query"] and "validation_error" in stats


# ------------------------------------------------------------------------------ CLI

def test_terms_cli_offline_flow(tmp_path):
    runner = CliRunner()
    db = tmp_path / "c.sqlite"
    proto = tmp_path / "p.json"
    proto.write_text(json.dumps(PROTOCOL))

    def run(*a):
        r = runner.invoke(app, ["--db", str(db), *a])
        assert r.exit_code == 0, r.output + str(r.exception)
        return r.output

    run("init", "t")
    run("protocol", "set", str(proto))
    assert "no known-relevant papers" in run("terms", "lint")
    run("terms", "expand", "--offline", "--no-apply")
    rows = json.loads(run("terms", "list", "--status", "proposed"))
    assert rows and {"id", "term", "origins"} <= set(rows[0])
    run("terms", "accept", str(rows[0]["id"]), "--reviewer", "alim")
    run("terms", "reject", str(rows[1]["id"]), "--reviewer", "alim", "--reason", "off topic")
    run("terms", "add", "1", "resume", "--reviewer", "alim")
    applied = json.loads(run("terms", "apply", "--offline"))
    assert applied["version"] == 2
    assert "resume" in json.loads(run("protocol", "show"))["content"]["search_terms"][1]
    out = tmp_path / "strategy.md"
    run("terms", "report", "-o", str(out))
    assert "Search strategy development" in out.read_text()
