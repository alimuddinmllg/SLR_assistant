import httpx
import pytest
import respx

from slr_assistant.protocol import freeze
from slr_assistant.search import connectors as C
from slr_assistant.search.http import HttpError, PoliteClient
from slr_assistant.search.importers import parse_bibtex, parse_ris
from slr_assistant.search.normalize import norm_arxiv, norm_doi, norm_title
from slr_assistant.search.run import import_file, run_database_search


def client():
    return PoliteClient(min_interval={"api.openalex.org": 0, "api.semanticscholar.org": 0, "export.arxiv.org": 0},
                        sleep=lambda s: None)


OA_WORK = {
    "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1145/3658644.3690291", "display_name": "Detecting <i>Prompt</i> Injection in PDFs",
    "publication_year": 2024, "type": "article", "cited_by_count": 12,
    "abstract_inverted_index": {"We": [0], "detect": [1], "injections": [2]},
    "authorships": [{"author": {"display_name": "Jane Doe"}}],
    "primary_location": {"landing_page_url": "https://dl.acm.org/x", "source": {"display_name": "Proceedings of ACM CCS"}},
    "locations": [{"landing_page_url": "https://arxiv.org/abs/2401.01234v2", "pdf_url": "https://arxiv.org/pdf/2401.01234"}],
    "referenced_works": ["https://openalex.org/W9"],
}


def test_normalisers():
    assert norm_doi("https://doi.org/10.1000/ABC.def).") == "10.1000/abc.def"
    assert norm_doi("no doi") is None
    assert norm_arxiv("https://arxiv.org/pdf/2302.12173v3") == "2302.12173"
    assert norm_arxiv("arXiv:cs/0112017v1") == "cs/0112017"
    assert norm_arxiv("10.1145/3576915.3623172") is None
    assert norm_title("  Détection — of <b>PDF</b> injections! ") == "detection of pdf injections"


@respx.mock
def test_openalex_pagination_abstract_and_ids():
    route = respx.get("https://api.openalex.org/works").mock(side_effect=[
        httpx.Response(200, json={"results": [OA_WORK], "meta": {"next_cursor": "c2"}}),
        httpx.Response(200, json={"results": [{**OA_WORK, "id": "https://openalex.org/W2", "doi": None}],
                                  "meta": {"next_cursor": None}}),
    ])
    res = C.search_openalex(client(), '"prompt injection" AND PDF', 2022, 2025, max_results=10)
    assert route.call_count == 2
    assert route.calls[0].request.url.params["filter"] == "from_publication_date:2022-01-01,to_publication_date:2025-12-31"
    assert route.calls[1].request.url.params["cursor"] == "c2"
    r = res.records[0]
    assert r["title"] == "Detecting Prompt Injection in PDFs"
    assert r["abstract"] == "We detect injections"
    assert r["doi"] == "10.1145/3658644.3690291" and r["arxiv_id"] == "2401.01234"
    assert r["pub_type"] == "conference" and r["citation_count"] == 12
    assert res.query_sent == '"prompt injection" AND PDF'


@respx.mock
def test_semantic_scholar_bulk_token_and_query_syntax():
    assert C.s2_query([["prompt injection", "jailbreak"], ["PDF"]]) == '("prompt injection" | jailbreak) + PDF'
    p = {"paperId": "abc", "title": "T", "abstract": "A", "year": 2023, "venue": "arXiv.org",
         "externalIds": {"ArXiv": "2302.12173", "DOI": "10.48550/arXiv.2302.12173"}, "authors": [{"name": "K G"}],
         "citationCount": 300, "openAccessPdf": {"url": "https://arxiv.org/pdf/2302.12173"}, "publicationTypes": ["JournalArticle"]}
    respx.get("https://api.semanticscholar.org/graph/v1/paper/search/bulk").mock(side_effect=[
        httpx.Response(200, json={"data": [p], "token": "t2"}), httpx.Response(200, json={"data": [p], "token": None})])
    res = C.search_semantic_scholar(client(), "q", 2020, None, max_results=5)
    assert len(res.records) == 2
    assert res.records[0]["pub_type"] == "preprint" and res.records[0]["arxiv_id"] == "2302.12173"
    assert res.params["year"] == "2020-"


ATOM = """<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2302.12173v2</id><published>2023-02-23T00:00:00Z</published><updated>2023-05-05T00:00:00Z</updated>
<title>Not what you've signed up for:
 Compromising Real-World LLM-Integrated Applications</title><summary>Indirect prompt injection.</summary>
<author><name>Kai Greshake</name></author><link title="pdf" href="http://arxiv.org/pdf/2302.12173v2"/></entry>
</feed>"""


@respx.mock
def test_arxiv_parse_and_error():
    respx.get("https://export.arxiv.org/api/query").mock(return_value=httpx.Response(200, text=ATOM))
    res = C.search_arxiv(client(), 'all:"prompt injection"', 2023, 2024, max_results=5)
    r = res.records[0]
    assert r["arxiv_id"] == "2302.12173" and r["year"] == 2023 and r["pub_type"] == "preprint"
    assert r["title"].startswith("Not what you've signed up for: Compromising")
    assert "submittedDate:[202301010000 TO 202412312359]" in res.query_sent
    err = ATOM.replace("http://arxiv.org/abs/2302.12173v2", "http://arxiv.org/api/errors#bad")
    with pytest.raises(RuntimeError, match="arXiv API error"):
        C.parse_arxiv_feed(err)


@respx.mock
def test_http_retries_then_succeeds_and_gives_up():
    sleeps = []
    c = PoliteClient(min_interval={"x.org": 0}, sleep=sleeps.append, max_retries=2)
    respx.get("https://x.org/a").mock(side_effect=[httpx.Response(429, headers={"Retry-After": "3"}),
                                                   httpx.Response(503), httpx.Response(200, json={"ok": 1})])
    assert c.get_json("https://x.org/a") == {"ok": 1}
    assert sleeps[:2] == [3.0, 2]
    respx.get("https://x.org/b").mock(return_value=httpx.Response(500))
    with pytest.raises(HttpError, match="giving up"):
        c.get("https://x.org/b")
    respx.get("https://x.org/c").mock(return_value=httpx.Response(404, text="nope"))
    with pytest.raises(HttpError, match="404"):
        c.get("https://x.org/c")


@respx.mock
def test_run_search_logs_exact_query_and_failures(store):
    respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(200, json={"results": [OA_WORK], "meta": {"next_cursor": None}}))
    res = run_database_search(store, "openalex", client=client())
    run = store.get("search_run", res["run_id"])
    assert run["status"] == "ok" and run["n_results"] == 1 and run["protocol_version"] == 1
    assert run["query_sent"] == '("prompt injection" OR "indirect prompt injection") AND (PDF OR document) AND (detection OR detector)'
    assert store.scalar("SELECT discovery_path FROM record") == "search:openalex"
    respx.get("https://api.semanticscholar.org/graph/v1/paper/search/bulk").mock(return_value=httpx.Response(403, text="x"))
    with pytest.raises(HttpError):
        run_database_search(store, "semantic_scholar", client=client())
    failed = store.one("SELECT * FROM search_run WHERE source='semantic_scholar'")
    assert failed["status"] == "failed" and "403" in failed["error"]
    with pytest.raises(ValueError):
        run_database_search(store, "scopus", client=client())


def test_formal_mode_blocks_unfrozen_search(store):
    from slr_assistant.protocol import ProtocolError
    store.set_mode("formal")
    with pytest.raises(ProtocolError):
        run_database_search(store, "openalex", client=client())
    freeze(store)


RIS = """TY  - JOUR
TI  - Prompt injection detection
  in documents
AU  - Doe, Jane
AU  - Roe, R.
PY  - 2024///
JO  - Computers & Security
DO  - 10.1016/j.cose.2024.103000
AB  - We study detection.
ER  -

TY  - CPAPER
T1  - Second paper
Y1  - 2023
UR  - https://arxiv.org/abs/2310.00001
ER  -
TY  - GEN
AB  - no title, skipped
ER  -
"""

BIB = r"""@comment{ignored}
@article{doe2024,
  title = {Prompt {Injection} Detection in {PDF} Files},
  author = {Doe, Jane and M{\"u}ller, Hans},
  journal = {arXiv preprint arXiv:2401.01234},
  year = 2024,
  abstract = "Text with {braces}, commas",
}
@inproceedings{roe23, title="Hidden text attacks", booktitle={Proceedings of USENIX Security}, year={2023},
  doi={10.5555/abc}}
@misc{x, author={A}}
"""


def test_ris_parser():
    recs = parse_ris(RIS)
    assert len(recs) == 2
    a, b = recs
    assert a["title"] == "Prompt injection detection in documents" and a["year"] == 2024
    assert a["authors"] == ["Doe, Jane", "Roe, R."] and a["pub_type"] == "journal" and a["doi"] == "10.1016/j.cose.2024.103000"
    assert b["arxiv_id"] == "2310.00001" and b["pub_type"] == "conference"


def test_bibtex_parser():
    recs = parse_bibtex(BIB)
    assert len(recs) == 2
    a, b = recs
    assert a["title"] == "Prompt Injection Detection in PDF Files"
    assert a["authors"] == ["Doe, Jane", "Müller, Hans"]
    assert a["arxiv_id"] == "2401.01234" and a["pub_type"] == "preprint" and a["year"] == 2024
    assert a["abstract"] == "Text with braces, commas"
    assert b["pub_type"] == "conference" and b["doi"] == "10.5555/abc"


def test_import_file(store, tmp_path):
    f = tmp_path / "zotero.ris"
    f.write_text(RIS, encoding="utf-8")
    res = import_file(store, f)
    assert res["n"] == 2
    run = store.get("search_run", res["run_id"])
    assert run["kind"] == "import" and run["source"] == "import:zotero.ris"
    with pytest.raises(ValueError):
        import_file(store, tmp_path / "x.csv") if (tmp_path / "x.csv").write_text("a") else None


@respx.mock
def test_snowball_backward_and_forward(store):
    from slr_assistant.dedup import dedup
    from slr_assistant.search.run import run_snowball

    respx.get("https://api.openalex.org/works").mock(side_effect=[
        httpx.Response(200, json={"results": [OA_WORK], "meta": {"next_cursor": None}}),  # initial search
        httpx.Response(200, json={"results": [{**OA_WORK, "id": "https://openalex.org/W9", "doi": "10.1145/ref.9",
                                               "display_name": "A cited reference"}]}),  # backward batch
        httpx.Response(200, json={"results": [{**OA_WORK, "id": "https://openalex.org/W7", "doi": "10.1145/citing.7",
                                               "display_name": "A citing paper"}], "meta": {"next_cursor": None}}),
    ])
    respx.get("https://api.openalex.org/works/W1").mock(return_value=httpx.Response(200, json=OA_WORK))
    run_database_search(store, "openalex", client=client())
    dedup(store)
    rid = store.scalar("SELECT id FROM report")
    b = run_snowball(store, rid, "backward", client=client())
    f = run_snowball(store, rid, "forward", client=client())
    assert b["n"] == 1 and f["n"] == 1
    kinds = {r["kind"] for r in store.query("SELECT kind FROM search_run")}
    assert {"snowball_backward", "snowball_forward"} <= kinds
    paths = {r["discovery_path"] for r in store.query("SELECT discovery_path FROM record")}
    assert f"snowball:backward:report{rid}" in paths
    import pytest as _p
    with _p.raises(ValueError):
        run_snowball(store, rid, "sideways", client=client())


@respx.mock
def test_http_spent_daily_budget_fails_fast():
    sleeps = []
    c = PoliteClient(min_interval={"x.org": 0}, sleep=sleeps.append, max_retries=4)
    respx.get("https://x.org/d").mock(return_value=httpx.Response(
        429, json={"error": "Rate limit exceeded", "message": "Insufficient budget. This request has no API key"}))
    with pytest.raises(HttpError, match="OPENALEX_API_KEY"):
        c.get("https://x.org/d")
    assert sleeps == []
