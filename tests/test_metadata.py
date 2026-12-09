"""Title, DOI, year, venue, author and abstract detection on front pages that fooled v0.2."""

from __future__ import annotations

from pathlib import Path

import httpx
import pymupdf
import pytest
import respx

from slr_assistant.pdf.metadata import enrich_online, extract_metadata, find_doi, find_venue, find_year
from slr_assistant.search.http import PoliteClient

ABSTRACT = ("This study evaluates a detector on three public datasets and reports pixel-level and image-level "
            "scores for every category, with a counterfactual masking analysis and size-matched random controls.")


def _pdf(path: Path, lines: list[tuple[float, float, str, float, bool]], meta: dict | None = None) -> Path:
    """lines: (x, y, text, size, bold) on an A4 page."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for x, y, text, size, bold in lines:
        page.insert_text((x, y), text, fontsize=size, fontname="hebo" if bold else "helv")
    if meta:
        doc.set_metadata(meta)
    doc.save(path)
    doc.close()
    return path


def _body(y0: float, n: int = 8) -> list[tuple[float, float, str, float, bool]]:
    words = ABSTRACT.split()
    return [(72, y0 + 14 * i, " ".join(words[(i * 6) % len(words):(i * 6) % len(words) + 6]), 10, False)
            for i in range(n)]


@pytest.fixture
def article_banner(tmp_path: Path) -> Path:
    """Journal article: 'Research Article' banner, volume line and DOI above a 20 pt title."""
    return _pdf(tmp_path / "article.pdf", [
        (72, 70, "Research Article", 10, False),
        (72, 83, "Volume 3(1), 2027, 33-52", 10, True),
        (72, 96, "https://doi.org/10.53623/amms.v3i1.1281", 10, False),
        (72, 125, "Interpretable Spatial Localisation for Visual", 20, True),
        (72, 150, "Anomaly Detection in Industrial Monitoring", 20, True),
        (72, 185, "Alimuddin Melleng1*, Soffian Mohammad2, Muhammad Yusuf1", 12, True),
        (72, 205, "1Faculty of Engineering, University of Muhammadiyah Sorong", 9, False),
        (72, 225, "SUBMITTED: 29 June 2026; REVISED: 29 September 2026; ACCEPTED: 11 October 2026", 9, True),
        (72, 250, "ABSTRACT: " + ABSTRACT[:80], 11, False),
        *_body(264),
        (72, 400, "Keywords: anomaly detection", 10, False),
    ], meta={"author": "Honest-Man", "creator": "Microsoft Word"})


@pytest.fixture
def thesis_cover(tmp_path: Path) -> Path:
    """Repository thesis cover: degree statement in the same size as the title, award date below."""
    return _pdf(tmp_path / "thesis.pdf", [
        (72, 205, "DOCTOR OF PHILOSOPHY", 12, False),
        (72, 245, "Intelligent methods for analyzing veracity and helpfulness of online reviews", 12, False),
        (72, 335, "Melleng, Alimuddin", 12, False),
        (72, 364, "Award date:", 10, False),
        (72, 374, "2024", 10, False),
        (72, 404, "Awarding institution:", 10, False),
        (72, 414, "Queen's University Belfast", 10, False),
        (72, 444, "Link to publication", 10, False),
        (72, 826, "Download date: 01. Oct. 2026", 8, False),
    ])


@pytest.fixture
def proceedings_footer(tmp_path: Path) -> Path:
    """ACL-style paper: venue, place/date and DOI in the page-1 footer; authors in columns."""
    return _pdf(tmp_path / "ranlp.pdf", [
        (90, 80, "Data Fusion for Better Fake Reviews Detection", 14.3, True),
        (90, 130, "Alimuddin Melleng", 12, True),
        (250, 130, "Anna Jurek-Loughrey", 12, True),
        (420, 130, "Deepak P", 12, True),
        (90, 145, "Queen's University Belfast, UK", 12, False),
        (90, 230, "Abstract", 12, True),
        *_body(250),
        (90, 380, "1 Introduction", 12, True),
        (72, 800, "Proceedings of Recent Advances in Natural Language Processing, pages 730-738", 9, False),
        (72, 810, "Varna, Sep 4-6, 2023", 9, False),
        (72, 820, "https://doi.org/10.26615/978-954-452-092-2_079", 9, False),
    ], meta={"title": "A Different Title In The Metadata", "creator": "LaTeX with hyperref",
             "creationDate": "D:20230816024949Z"})


@pytest.fixture
def caps_journal(tmp_path: Path) -> Path:
    """All-caps title, journal/issue line as the page footer, no DOI."""
    return _pdf(tmp_path / "jurnal.pdf", [
        (72, 71, "USING CROWDSOURCING FOR PROJECT MANAGEMENT", 12, True),
        (72, 97, "Alimuddin Melleng", 11, True),
        (72, 109, "Dosen Fakultas Teknik Universitas Muhammadiyah Sorong", 11, False),
        (72, 134, "Abstrak", 11, True),
        *_body(150),
        (72, 270, "Keywords : Crowdsourcing, benefits", 11, True),
        (72, 728, "JURNAL INSECT, Volume I Nomor 1, Oktober 2015", 12, True),
    ])


def test_banner_is_not_the_title_and_doi_year_found(article_banner: Path) -> None:
    md = extract_metadata(article_banner)
    assert md.title == "Interpretable Spatial Localisation for Visual Anomaly Detection in Industrial Monitoring"
    assert md.doi == "10.53623/amms.v3i1.1281"
    assert md.year == 2027 and "issue_line" in md.sources["year"]  # the volume line beats the acceptance date
    assert md.authors == ["Alimuddin Melleng", "Soffian Mohammad", "Muhammad Yusuf"]
    assert md.abstract and md.abstract.startswith("This study evaluates")


def test_thesis_cover(thesis_cover: Path) -> None:
    md = extract_metadata(thesis_cover)
    assert md.title == "Intelligent methods for analyzing veracity and helpfulness of online reviews"
    assert md.year == 2024  # award date, not the download date
    assert md.venue == "PhD thesis, Queen's University Belfast" and md.pub_type == "thesis"
    assert md.authors == ["Alimuddin Melleng"]
    assert md.doi is None


def test_proceedings_footer(proceedings_footer: Path) -> None:
    md = extract_metadata(proceedings_footer)
    assert md.title == "Data Fusion for Better Fake Reviews Detection"  # page beats a stale metadata title
    assert md.doi == "10.26615/978-954-452-092-2_079"
    assert md.year == 2023
    assert md.venue == "Proceedings of Recent Advances in Natural Language Processing"
    assert md.pub_type == "conference"
    assert md.authors == ["Alimuddin Melleng", "Anna Jurek-Loughrey", "Deepak P"]


def test_all_caps_title_and_journal_footer(caps_journal: Path) -> None:
    md = extract_metadata(caps_journal)
    assert md.title == "Using Crowdsourcing for Project Management"
    assert md.year == 2015
    assert md.venue == "JURNAL INSECT" and md.pub_type == "journal"


def test_metadata_title_used_only_as_fallback(tmp_path: Path) -> None:
    p = _pdf(tmp_path / "x.pdf", [(72, 400, "x", 10, False)], meta={"title": "Graph Neural Networks for Fraud"})
    md = extract_metadata(p)
    assert md.title == "Graph Neural Networks for Fraud" and md.sources["title"] == "pdf_metadata"


def test_text_rules() -> None:
    assert find_doi(["see doi: 10.1145/3292500.3330701.", ""]) == "10.1145/3292500.3330701"
    assert find_doi(["no doi here", "DOI 10.1000/xyz123"]) == "10.1000/xyz123"
    assert find_year("Body mentions March 2019 once.", margin_text="")[0] is None
    assert find_year("© 2021 Elsevier B.V.")[0] == 2021
    assert find_venue(["IEEE Transactions on Knowledge and Data Engineering, Vol. 35, No. 2"]) == (
        "IEEE Transactions on Knowledge and Data Engineering", "journal")
    assert find_venue(["arXiv:2401.01234v2 [cs.CL] 3 Jan 2024"]) == ("arXiv", "preprint")


@respx.mock
def test_online_fills_gaps_but_page_year_wins(article_banner: Path) -> None:
    respx.get("https://api.openalex.org/works/doi:10.53623/amms.v3i1.1281").mock(return_value=httpx.Response(200, json={
        "id": "https://openalex.org/W1", "display_name": "Interpretable Spatial Localisation for Visual Anomaly "
        "Detection in Industrial Monitoring Systems", "publication_year": 2026, "doi": "https://doi.org/10.53623/amms.v3i1.1281",
        "type": "article", "primary_location": {"source": {"display_name": "Advanced Mechanical and Mechatronic Systems"}},
        "authorships": [{"author": {"display_name": "A. Melleng"}}]}))
    md = enrich_online(extract_metadata(article_banner), PoliteClient(sleep=lambda s: None))
    assert md.venue == "Advanced Mechanical and Mechatronic Systems" and md.sources["venue"] == "openalex"
    assert md.year == 2027  # printed volume year kept; the disagreement is noted
    assert any("2026" in n for n in md.notes)
    assert md.authors[0] == "Alimuddin Melleng"  # the page's full names are kept


@respx.mock
def test_online_record_with_other_title_is_ignored(proceedings_footer: Path) -> None:
    respx.get(url__startswith="https://api.openalex.org/works/doi:").mock(return_value=httpx.Response(200, json={
        "id": "https://openalex.org/W2", "display_name": "Something Entirely Unrelated About Proteins",
        "publication_year": 1999, "primary_location": {"source": {"display_name": "Wrong Venue"}}}))
    md = enrich_online(extract_metadata(proceedings_footer), PoliteClient(sleep=lambda s: None))
    assert md.year == 2023 and md.venue.startswith("Proceedings of Recent Advances")
    assert any("different title" in n for n in md.notes)


@respx.mock
def test_title_lookup_finds_doi_for_thesis(thesis_cover: Path) -> None:
    respx.get("https://api.openalex.org/works").mock(return_value=httpx.Response(200, json={"results": [{
        "id": "https://openalex.org/W3", "display_name": "Intelligent methods for analyzing veracity and helpfulness "
        "of online reviews", "publication_year": 2026, "doi": "https://doi.org/10.17034/32640516", "type": "dissertation"}]}))
    md = enrich_online(extract_metadata(thesis_cover), PoliteClient(sleep=lambda s: None))
    assert md.doi == "10.17034/32640516" and md.sources["doi"] == "openalex"
    assert md.year == 2024  # award date beats the repository's deposit year


def test_add_pdf_stores_metadata(tmp_path: Path, proceedings_footer: Path) -> None:
    from slr_assistant.cli import _add_pdf
    from slr_assistant.db import Store

    s = Store(tmp_path / "m.sqlite")
    s.init_project("m")
    r = _add_pdf(s, proceedings_footer, None, None, None, None, False)
    rep = s.get("report", r["report_id"])
    assert rep["title"] == "Data Fusion for Better Fake Reviews Detection"
    assert rep["year"] == 2023 and rep["doi"] == "10.26615/978-954-452-092-2_079"
    assert rep["venue"].startswith("Proceedings of") and rep["pub_type"] == "conference"
    assert rep["abstract"]
