"""Command-line interface: `slr --help`.

The database path comes from --db or the SLR_DB environment variable (default ./review.slr.sqlite).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import typer

from . import appraisal as A
from . import claims as CL
from . import compare as CMP
from . import dedup as D
from . import gaps as G
from . import gate as GT
from . import protocol as P
from . import ranking as R
from . import registry as REG
from . import screening as S
from .db import Store, now
from .export import report as X
from .models import GapClaim, Mode, Protocol

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Evidence-first systematic literature review assistant for ML/AI research.")
protocol_app = typer.Typer(no_args_is_help=True, help="Versioned review protocol.")
screen_app = typer.Typer(no_args_is_help=True, help="Title/abstract and full-text screening.")
evidence_app = typer.Typer(no_args_is_help=True, help="Evidence Registry: inspect, confirm, correct.")
gap_app = typer.Typer(no_args_is_help=True, help="Research-gap cards and the opportunity map.")
claim_app = typer.Typer(no_args_is_help=True, help="Evidence-linked synthesis claims.")
gate_app = typer.Typer(no_args_is_help=True, help="Submission-ready gate.")
export_app = typer.Typer(no_args_is_help=True, help="Exports: report, matrix, PRISMA, bundle.")
terms_app = typer.Typer(no_args_is_help=True, help="Search-term expansion: find every way papers name each concept.")
for name, sub in (("protocol", protocol_app), ("terms", terms_app), ("screen", screen_app), ("evidence", evidence_app), ("gap", gap_app),
                  ("claim", claim_app), ("gate", gate_app), ("export", export_app)):
    app.add_typer(sub, name=name)

_state: dict[str, Any] = {"db": None}


@app.callback()
def main(db: Optional[str] = typer.Option(None, "--db", help="Review database file (env SLR_DB).")) -> None:
    _state["db"] = db or os.environ.get("SLR_DB", "review.slr.sqlite")


def store() -> Store:
    return Store(_state["db"] or os.environ.get("SLR_DB", "review.slr.sqlite"))


def out(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, ensure_ascii=False, default=str) if not isinstance(obj, str) else obj)


def fail(msg: str) -> None:
    typer.secho(f"error: {msg}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


# ------------------------------------------------------------------------------ project

@app.command()
def init(name: str, mode: Mode = typer.Option(Mode.EXPLORATION, help="exploration or formal")) -> None:
    """Create a new review database."""
    s = store()
    try:
        s.init_project(name, mode.value)
    except RuntimeError as e:
        fail(str(e))
    out(f"initialised '{name}' ({mode.value}) in {s.path}")


@app.command("mode")
def set_mode(mode: Mode) -> None:
    """Switch between exploration and formal review."""
    store().set_mode(mode.value)
    out(f"mode: {mode.value}")


@app.command()
def status() -> None:
    """Counts across the pipeline."""
    s = store()
    rec: dict[str, Any] = dict(D.reconcile(s))
    rec.update({
        "mode": (s.project() or {}).get("mode"),
        "protocol_version": s.scalar("SELECT max(version) FROM protocol_version"),
        "documents": s.scalar("SELECT count(*) FROM document"),
        "evidence": {r["status"]: r["n"] for r in s.query("SELECT status, count(*) n FROM evidence GROUP BY status")},
        "gap_cards": s.scalar("SELECT count(*) FROM gap_card"),
    })
    out(rec)


# ------------------------------------------------------------------------------ protocol

@protocol_app.command("set")
def protocol_set(file: Path, note: Optional[str] = typer.Option(None, help="Reason, required once frozen.")) -> None:
    """Save a protocol JSON file as a new version."""
    try:
        v = P.save_protocol(store(), Protocol(**json.loads(file.read_text(encoding="utf-8"))), note)
    except (P.ProtocolError, ValueError) as e:
        fail(str(e))
    out(f"protocol v{v} saved")


@protocol_app.command("freeze")
def protocol_freeze(registration: Optional[str] = typer.Option(None, help="e.g. OSF registration URL")) -> None:
    try:
        v = P.freeze(store(), registration)
    except P.ProtocolError as e:
        fail(str(e))
    out(f"protocol v{v} frozen")


@protocol_app.command("show")
def protocol_show() -> None:
    s = store()
    out(P.latest_version(s))


@protocol_app.command("queries")
def protocol_queries() -> None:
    """Show the exact query strings each source will receive."""
    from .search.connectors import s2_query

    proto = P.current_protocol(store())
    out({"openalex": P.boolean_query(proto.search_terms), "semantic_scholar": s2_query(proto.search_terms),
         "arxiv": P.arxiv_query(proto.search_terms)})


# ------------------------------------------------------------------------------ terms

def _llm_backend(use: bool) -> Any:
    if not use:
        return None
    from .llm.backend import make_backend

    return make_backend(log=lambda m: typer.secho(m, fg=typer.colors.YELLOW, err=True))


@terms_app.command("expand")
def terms_expand(
    llm: bool = typer.Option(False, "--llm", help="Also ask the local model (Ollama) for terms and to label mined ones."),
    offline: bool = typer.Option(False, help="No network: variants and thesaurus only, nothing validated."),
    mine: bool = typer.Option(True, help="Mine vocabulary from relevant papers the query misses."),
    validate: bool = typer.Option(True, help="Test each candidate against OpenAlex before accepting it."),
    apply_: bool = typer.Option(True, "--apply/--no-apply", help="Write accepted terms into a new protocol version."),
    seed: list[str] = typer.Option([], "--seed", help="DOI of a paper you know is relevant (repeatable)."),
    thesaurus: Optional[Path] = typer.Option(None, help="Extra thesaurus JSON (same format as the built-in one)."),
    max_checks: int = typer.Option(60, help="Most candidates validated live (one OpenAlex request each)."),
) -> None:
    """Find synonyms, variants, acronyms and the terms relevant papers actually use; validate; apply."""
    from .terms.expand import expand

    s = store()
    try:
        res = expand(s, backend=_llm_backend(llm), online=not offline, mine=mine, validate=validate,
                     auto_apply=apply_, thesaurus=str(thesaurus) if thesaurus else None, seeds=seed,
                     max_checks=max_checks, log=lambda m: typer.echo(m, err=True))
    except P.ProtocolError as e:
        fail(str(e))
    out(res)
    if isinstance(res.get("applied"), dict) and res["applied"].get("error"):
        typer.secho("protocol is frozen: review with `slr terms list`, then `slr terms apply --note \"reason\"` "
                    "(recorded as a deviation)", fg=typer.colors.YELLOW, err=True)


@terms_app.command("list")
def terms_list(status: Optional[str] = typer.Option(None, help="accepted | rejected | proposed"),
               run: Optional[int] = typer.Option(None, help="expansion run id (default: latest)")) -> None:
    """Candidates of an expansion run with origin, live checks and decision."""
    from .terms.expand import latest_run

    s = store()
    rid = run or latest_run(s)
    sql = "SELECT id, block, term, relation, status, reason, checks, origins FROM term_candidate WHERE term_run_id=?"
    params: list[Any] = [rid]
    if status:
        sql += " AND status=?"
        params.append(status)
    rows = s.query(sql + " ORDER BY block, status, score DESC", params)
    for r in rows:
        ck = r.pop("checks") or {}
        r["new_hits"], r["on_topic"] = ck.get("new_hits"), ck.get("on_topic")
        r["origins"] = sorted({o.get("source") for o in r["origins"] or []})
    out(rows)


@terms_app.command("accept")
def terms_accept(ids: list[int], reviewer: str = typer.Option(...), reason: Optional[str] = None) -> None:
    from .terms.expand import decide

    for i in ids:
        decide(store(), i, "accepted", reviewer, reason)
    out(f"{len(ids)} accepted; run `slr terms apply` to update the protocol")


@terms_app.command("reject")
def terms_reject(ids: list[int], reviewer: str = typer.Option(...), reason: str = typer.Option(...)) -> None:
    from .terms.expand import decide

    for i in ids:
        decide(store(), i, "rejected", reviewer, reason)
    out(f"{len(ids)} rejected")


@terms_app.command("add")
def terms_add(block: int, term: str, reviewer: str = typer.Option(...)) -> None:
    """Add your own term to a block (logged as manual)."""
    from .terms.expand import add_manual

    try:
        cid = add_manual(store(), block, term, reviewer)
    except (ValueError, P.ProtocolError) as e:
        fail(str(e))
    out(f"term {cid} added; run `slr terms apply` to update the protocol")


@terms_app.command("apply")
def terms_apply(note: Optional[str] = typer.Option(None, help="Reason; required once the protocol is frozen."),
                offline: bool = typer.Option(False, help="Skip the live known-paper recall check.")) -> None:
    """Write accepted terms into a new protocol version."""
    from .terms.expand import apply

    try:
        out(apply(store(), note=note, client=None if offline else _client()))
    except P.ProtocolError as e:
        fail(str(e))


def _client() -> Any:
    from .search.http import PoliteClient

    return PoliteClient()


@terms_app.command("report")
def terms_report(output: Optional[Path] = typer.Option(None, "-o", help="write Markdown here")) -> None:
    """Search-strategy development appendix (PRISMA-S): every term, its origin and why it was kept or dropped."""
    from .terms.expand import strategy_report

    md = strategy_report(store())
    if output:
        output.write_text(md, encoding="utf-8")
        out(f"written {output}")
    else:
        out(md)


@terms_app.command("lint")
def terms_lint() -> None:
    """PRESS-style checks of the current search strategy."""
    from .terms.lint import lint

    s = store()
    out(lint(P.current_protocol(s), GT.meta_get(s, "gold_set")))


# ------------------------------------------------------------------------------ search

@app.command()
def search(source: str = typer.Argument(..., help="openalex | semantic_scholar | arxiv | openalex_semantic | similar"
                                                  " | all (the three databases) | everything (all + semantic + similar)"),
           max_results: int = typer.Option(200, "--max")) -> None:
    """Run a logged search under the current protocol. Long queries are split automatically."""
    from .search.run import run_database_search, run_semantic_search, run_similar

    s = store()
    if source in ("all", "everything"):
        sources = ["openalex", "semantic_scholar", "arxiv"]
        if source == "everything":
            sources += ["openalex_semantic", "similar"]
        if s.scalar("SELECT count(*) FROM term_run") == 0:
            typer.secho("note: search terms were never expanded; run `slr terms expand` first for better recall",
                        fg=typer.colors.YELLOW, err=True)
    else:
        sources = [source]
    results = []
    for src in sources:
        try:
            if src == "openalex_semantic":
                results.append(run_semantic_search(s, max_results=min(50, max_results)))
            elif src == "similar":
                from .terms.expand import seed_dois

                if source == "everything" and not seed_dois(s):
                    results.append({"source": src, "skipped": "no seed papers yet (gold set or included reports)"})
                    continue
                results.append(run_similar(s, max_results=max_results))
            else:
                results.append(run_database_search(s, src, max_results=max_results))
        except Exception as e:  # keep going: failed sources are logged for the coverage report
            results.append({"source": src, "error": str(e)[:300]})
    out(results)


@app.command("import")
def import_cmd(file: Path, fmt: Optional[str] = typer.Option(None, help="ris or bib")) -> None:
    """Import an RIS/BibTeX export (Zotero, Scopus, WoS, IEEE, ACM)."""
    from .search.run import import_file

    out(import_file(store(), file, fmt))


@app.command()
def snowball(report_id: int, direction: str = typer.Option("backward", help="backward | forward"),
             max_results: int = typer.Option(200, "--max")) -> None:
    """Citation chasing from a report via OpenAlex."""
    from .search.run import run_snowball

    out(run_snowball(store(), report_id, direction, max_results=max_results))


@app.command()
def dedup() -> None:
    """Reconcile records into reports and studies."""
    s = store()
    out({"run": D.dedup(s), "counts": D.reconcile(s)})


@app.command()
def merges() -> None:
    """List ambiguous merge candidates waiting for a human."""
    s = store()
    rows = s.query("SELECT m.*, a.title AS title_a, b.title AS title_b FROM merge_candidate m JOIN report a ON "
                   "a.id=m.report_a JOIN report b ON b.id=m.report_b WHERE m.status='pending'")
    out(rows)


@app.command("merge-resolve")
def merge_resolve(candidate_id: int, accept: bool = typer.Option(..., "--accept/--reject"),
                  reviewer: str = typer.Option(..., help="your name")) -> None:
    D.resolve_candidate(store(), candidate_id, accept, reviewer)
    out("ok")


def _lookup_default() -> bool:
    return not os.environ.get("SLR_OFFLINE")


@app.command("add-pdf")
def add_pdf(pdf: Path, title: Optional[str] = None, year: Optional[int] = None, doi: Optional[str] = None,
            arxiv: Optional[str] = None, ocr: bool = False,
            lookup: bool = typer.Option(None, "--lookup/--no-lookup",
                                        help="Check title/DOI/year/venue online (OpenAlex, Crossref). "
                                             "Default on unless SLR_OFFLINE is set.")) -> None:
    """Add a seed paper from a local PDF (creates record/report/study) and ingest it."""
    out(_add_pdf(store(), pdf, title, year, doi, arxiv, ocr, _lookup_default() if lookup is None else lookup))


def _add_pdf(s: Store, pdf: Path, title: Optional[str], year: Optional[int], doi: Optional[str], arxiv: Optional[str],
             ocr: bool, lookup: bool = False, client: Any = None) -> dict[str, Any]:
    from .ingest import ingest_pdf
    from .pdf.metadata import enrich_online, extract_metadata
    from .search.normalize import guess_pub_type, norm_arxiv, norm_doi

    md = extract_metadata(pdf)
    # values the user typed beat anything read from the file
    if title:
        md.title, md.sources["title"] = title, "user"
    if doi:
        md.doi, md.sources["doi"] = norm_doi(doi), "user"
    if year:
        md.year, md.sources["year"] = year, "user"
    if lookup:
        try:
            md = enrich_online(md, client or _client())
        except Exception as e:  # offline or blocked: keep what the page gave
            md.notes.append(f"online lookup failed: {str(e)[:200]}")
    t = md.title or pdf.stem
    ax = norm_arxiv(arxiv) or md.arxiv_id or norm_arxiv(pdf.stem)
    pub_type = md.pub_type or guess_pub_type(md.venue, None, ax, md.doi)
    run = s.insert("search_run", source="local_pdf", query_sent=f"seed PDF: {pdf.name}", kind="import",
                   executed_at=now(), status="ok", n_results=1)
    s.insert("record", search_run_id=run, source="local_pdf", source_id=pdf.name, title=t, year=md.year,
             doi=md.doi, arxiv_id=ax, venue=md.venue, authors=md.authors, abstract=md.abstract, pub_type=pub_type,
             discovery_path="seed:pdf", raw={"metadata_sources": md.sources, "metadata_notes": md.notes})
    D.dedup(s)
    rid = s.scalar("SELECT report_id FROM record WHERE search_run_id=?", (run,))
    res = ingest_pdf(s, rid, pdf, ocr=ocr)
    return {"report_id": rid, "title": t, "year": md.year, "doi": md.doi, "venue": md.venue,
            "metadata_sources": md.sources, "metadata_notes": md.notes, **res}


@app.command()
def ingest(report_id: int, pdf: Path, ocr: bool = typer.Option(False, help="OCR scanned pages (needs Tesseract)")) -> None:
    """Attach and parse the full-text PDF of a report."""
    from .ingest import ingest_pdf

    out(ingest_pdf(store(), report_id, pdf, ocr=ocr))


@app.command()
def extract(report_id: Optional[int] = typer.Argument(None, help="omit for all ingested reports"),
            llm: Optional[str] = typer.Option(None, help="Ollama model name to assist extraction, e.g. qwen3.5:9b")) -> None:
    """Extract metrics and methodological facts into the Evidence Registry, then verify them."""
    from .extract.pipeline import extract_report
    from .llm.backend import make_backend

    s = store()
    backend = None
    if llm:
        backend = make_backend(llm)
        if backend is None:
            fail("no local model is running (Strata or Ollama); start one or drop --llm")
    ids = [report_id] if report_id else [r["report_id"] for r in s.query("SELECT DISTINCT report_id FROM document")]
    res = {}
    for rid in ids:
        res[rid] = extract_report(s, rid, backend)
    out(res)


@app.command()
def appraise(study_id: Optional[int] = typer.Argument(None, help="omit for all studies with evidence")) -> None:
    """Suggest 12-aspect ratings (reviewer 'auto') and generate reviewer questions."""
    s = store()
    ids = [study_id] if study_id else [r["study_id"] for r in s.query("SELECT DISTINCT study_id FROM evidence")]
    out({sid: A.auto_appraise(s, sid) for sid in ids})


@app.command()
def rate(study_id: int, aspect: str, rating: str, reviewer: str = typer.Option(...),
         evidence: str = typer.Option("", help="comma-separated evidence ids"), rationale: str = "") -> None:
    """Record a human appraisal rating."""
    ids = [int(x) for x in evidence.split(",") if x.strip()]
    try:
        A.rate(store(), study_id, aspect, rating, reviewer, rationale, ids)
    except ValueError as e:
        fail(str(e))
    out("ok")


@app.command()
def questions(study_id: int) -> None:
    out(store().query("SELECT * FROM reviewer_question WHERE study_id=?", (study_id,)))


@app.command()
def checklist(study_id: Optional[int] = typer.Argument(None, help="omit for the standing questions only")) -> None:
    """The 12-aspect peer-review checklist: rating, paper-specific questions and questions to investigate yourself."""
    for i, c in enumerate(A.critical_questions(store(), study_id), 1):
        typer.echo(f"\n{i}. {c['title']}" + (f"  [{c['rating']} · {c['source']}]" if c["rating"] else ""))
        typer.echo(f"   {c['guide']}")
        if c["rationale"]:
            typer.echo(f"   found: {c['rationale']}")
        for q in c["paper_questions"]:
            typer.echo(f"   * this paper: {q['question']}")
        for q in c["questions"]:
            typer.echo(f"   - {q}")


@app.command("fetch-pdfs")
def fetch_pdfs(limit: int = typer.Option(10, help="How many papers"),
               out_dir: Path = typer.Option(None, help="Where PDFs are saved (default <db>_pdfs)"),
               llm: Optional[str] = typer.Option(None, help="Ollama model to assist extraction")) -> None:
    """Download open-access PDFs of the most relevant papers, then read, extract, appraise and re-rank."""
    from .fetch import fetch_and_read
    from .search.http import PoliteClient

    s = store()
    backend = None
    if llm:
        from .llm.backend import make_backend

        backend = make_backend(llm, log=lambda m: typer.echo(m, err=True))
    folder = out_dir or Path(str(s.path).replace(".slr.sqlite", "") + "_pdfs")
    out(fetch_and_read(s, folder, PoliteClient(min_interval={"arxiv.org": 3.0}), limit=limit, backend=backend,
                       log=lambda m: typer.echo(m, err=True)))


@app.command("appraisal-kappa")
def appraisal_kappa(reviewer1: str, reviewer2: str) -> None:
    out(A.appraisal_kappa(store(), reviewer1, reviewer2))


@app.command()
def rank() -> None:
    """Compute the five ranking dimensions (no combined score)."""
    out(R.rank_all(store()))


@app.command()
def ranked(dimension: str = "relevance", rq: int = typer.Option(1, help="RQ number (relevance only)"),
           limit: int = 20) -> None:
    out(R.ranked(store(), dimension, rq - 1, limit))


# ------------------------------------------------------------------------------ screening

@screen_app.command("suggest")
def screen_suggest(stage: str = "title_abstract") -> None:
    out(S.suggest(store(), stage))


@screen_app.command("decide")
def screen_decide(report_id: int, decision: str, reviewer: str = typer.Option(...), reason: Optional[str] = None,
                  stage: str = "title_abstract") -> None:
    try:
        S.decide(store(), report_id, decision, reviewer, reason, stage)
    except ValueError as e:
        fail(str(e))
    out("ok")


@screen_app.command("status")
def screen_status(stage: str = "title_abstract") -> None:
    out(S.stage_summary(store(), stage))


@screen_app.command("kappa")
def screen_kappa(reviewer1: str, reviewer2: str, stage: str = "title_abstract") -> None:
    out(S.screening_kappa(store(), reviewer1, reviewer2, stage))


@screen_app.command("audit-sample")
def screen_audit(k: int = 10) -> None:
    """Random sample from the bottom of the ranking for a human audit."""
    out(S.low_rank_audit_sample(store(), k))


@screen_app.command("recall")
def screen_recall(stage: str = "title_abstract") -> None:
    out(S.suggestion_recall(store(), stage))


# ------------------------------------------------------------------------------ evidence

@evidence_app.command("list")
def evidence_list(study_id: Optional[int] = None, field: Optional[str] = None, status: Optional[str] = None) -> None:
    sql, params = "SELECT id, study_id, kind, field, value, unit, page, table_id, status, substr(snippet,1,120) snippet " \
                  "FROM evidence WHERE 1=1", []
    for col, v in (("study_id", study_id), ("field", field), ("status", status)):
        if v is not None:
            sql += f" AND {col}=?"
            params.append(v)
    out(store().query(sql + " ORDER BY id", params))


@evidence_app.command("show")
def evidence_show(evidence_id: int) -> None:
    s = store()
    e = s.get("evidence", evidence_id)
    if not e:
        fail("not found")
    deps = s.query("SELECT artifact, artifact_id FROM dependency WHERE evidence_id=?", (evidence_id,))
    out({**(e or {}), "dependents": deps})


@evidence_app.command("confirm")
def evidence_confirm(evidence_id: int, reviewer: str = typer.Option(...)) -> None:
    REG.confirm(store(), evidence_id, reviewer)
    out("confirmed")


@evidence_app.command("reject")
def evidence_reject(evidence_id: int, reviewer: str = typer.Option(...), reason: str = typer.Option(...)) -> None:
    REG.reject(store(), evidence_id, reviewer, reason)
    out("rejected")


@evidence_app.command("correct")
def evidence_correct(evidence_id: int, reviewer: str = typer.Option(...), value: Optional[str] = None,
                     conditions: Optional[str] = typer.Option(None, help='JSON, e.g. {"split_level":"base_document"}')) -> None:
    flagged = REG.correct(store(), evidence_id, reviewer, value, json.loads(conditions) if conditions else None)
    out({"flagged_for_update": flagged})


@app.command()
def compare(metric: Optional[str] = None) -> None:
    """Comparability blocks and pair verdicts (direct / conditional / narrative only)."""
    out(CMP.comparison_blocks(store(), metric=metric))


@app.command("conflicts")
def conflicts_cmd() -> None:
    out(CMP.conflicts(store()))


@app.command()
def coverage() -> None:
    out(CMP.coverage_map(store()))


# ------------------------------------------------------------------------------ gaps

@gap_app.command("create")
def gap_create(rq: int = typer.Option(..., help="RQ number"), population: str = typer.Option(...),
               condition: str = typer.Option(...), comparator: str = typer.Option(...), outcome: str = typer.Option(...),
               min_experiment: str = typer.Option(...), closure: str = typer.Option(...)) -> None:
    try:
        gid = G.create_gap(store(), rq - 1, GapClaim(population=population, condition=condition, comparator=comparator,
                                                     outcome=outcome), min_experiment, closure)
    except ValueError as e:
        fail(str(e))
    out(f"gap card G{gid} created")


@gap_app.command("investigate")
def gap_investigate(gap_id: int) -> None:
    out(G.investigate(store(), gap_id))


@gap_app.command("status")
def gap_status(gap_id: int, status: str, reviewer: str = typer.Option(...), note: Optional[str] = None) -> None:
    G.set_status(store(), gap_id, status, reviewer, note)
    out("ok")


@gap_app.command("map")
def gap_map() -> None:
    """Opportunity map: pursue now / quick win / partner or fund / skip."""
    out(G.opportunity_map(store()))


@gap_app.command("suggest")
def gap_suggest(min_share: float = typer.Option(0.5, help="Share of read papers weak on an aspect for a method gap"),
                llm: bool = typer.Option(True, "--llm/--no-llm", help="Use the local model (Ollama) when it runs"),
                refresh: bool = typer.Option(True, "--refresh/--keep", help="Replace earlier unreviewed suggestions")) -> None:
    """Find research gaps: what each read paper says it leaves open, compared across papers, with solution directions."""
    s = store()
    backend = _llm_backend(llm)
    ids = G.suggest_gaps(s, min_share=min_share, log=lambda m: typer.echo(m, err=True), backend=backend, refresh=refresh)
    if not ids:
        out({"suggested": 0, "hint": "read some full texts first (slr fetch-pdfs)" if not s.scalar(
            "SELECT count(*) FROM document") else "no new gaps; run with --refresh to rebuild them"})
        return
    for g in s.query(f"SELECT * FROM gap_card WHERE id IN ({','.join('?' * len(ids))}) ORDER BY id", ids):
        d = g["detail"] or {}
        typer.echo(f"\nG{g['id']}. {g['title']}  [{len(d.get('study_ids') or [])} papers, {d.get('source')}]")
        typer.echo(f"  Gap: {d.get('gap')}")
        typer.echo(f"  Evidence: {d.get('why')}")
        typer.echo(f"  Research question: {d.get('research_question')}")
        typer.echo(f"  Solution direction: {d.get('solution_direction')}")
        typer.echo(f"  Minimum experiment: {g['min_experiment']}")


@app.command("llm")
def llm_status() -> None:
    """Which local model the assistant will use (Strata first, then Ollama; see SLR_LLM_BACKEND)."""
    from .llm.backend import make_backend

    b = make_backend(log=lambda m: typer.echo(m, err=True))
    out({"backend": b.name if b else None, "url": getattr(b, "base_url", None) or getattr(b, "host", None),
         "choice": os.environ.get("SLR_LLM_BACKEND", "auto")})


@app.command("paper")
def paper_cmd(llm: bool = typer.Option(True, "--llm/--no-llm", help="Use the local model (Strata, else Ollama)."),
              out_dir: Optional[Path] = typer.Option(None, help="Default: <db name>_export")) -> None:
    """Full SLR paper draft (Markdown, LaTeX + BibTeX, Word) where every sentence about the literature cites
    verified quotes, plus the evidence sheet and the list of papers to find by hand."""
    from .paper import write_paper

    s = store()
    out(write_paper(s, out_dir or Path(str(s.path).replace(".slr.sqlite", "") + "_export"), _llm_backend(llm),
                    log=lambda m: typer.echo(m, err=True)))


@app.command("direction-paper")
def direction_paper_cmd(n: int = typer.Argument(1, help="Direction number in the research agenda (1 = top)."),
                        llm: bool = typer.Option(True, "--llm/--no-llm", help="Use the local model (Strata, else Ollama)."),
                        out_dir: Optional[Path] = typer.Option(None, help="Default: <db name>_export")) -> None:
    """Starting draft of a research paper for one research-agenda direction: introduction, related work and gap
    written only from verified quotes of the downloaded papers; plan, method, experiments and results left for you."""
    from .direction_paper import write_direction_paper

    s = store()
    try:
        res = write_direction_paper(s, out_dir or Path(str(s.path).replace(".slr.sqlite", "") + "_export"), n,
                                    _llm_backend(llm), log=lambda m: typer.echo(m, err=True))
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    out(res)


@app.command("refine")
def refine_cmd(draft: str = typer.Argument("paper_draft", help="paper_draft, direction1_draft, ..."),
               steps: str = typer.Option("refine,audit", help="Any of refine, audit, journal (comma-separated)."),
               venue: Optional[str] = typer.Option(None, help="Target journal for the journal check."),
               article_type: str = typer.Option("research article", "--type"),
               url: Optional[str] = typer.Option(None, help="Official author-guidelines page of the venue."),
               out_dir: Optional[Path] = typer.Option(None, help="Default: <db name>_export")) -> None:
    """Refine a draft in your voice (Academic Writing Refiner rules) and verify every edit in code; audit each
    cited claim against its quotes; check the draft against a journal's guidelines."""
    from .refine import run

    chosen = tuple(x.strip() for x in steps.split(",") if x.strip())
    bad = [x for x in chosen if x not in ("refine", "audit", "journal")]
    if bad:
        fail(f"unknown step: {', '.join(bad)}")
    if venue and "journal" not in chosen:
        chosen += ("journal",)
    s = store()
    try:
        res = run(s, out_dir or Path(str(s.path).replace(".slr.sqlite", "") + "_export"), draft,
                  _llm_backend("refine" in chosen or "audit" in chosen or bool(url)), chosen, venue, article_type, url,
                  _client() if url else None, log=lambda m: typer.echo(m, err=True))
    except ValueError as e:
        fail(str(e))
    out(res)


@app.command("missing-papers")
def missing_cmd(out_dir: Optional[Path] = typer.Option(None, help="Default: <db name>_export")) -> None:
    """List the relevant papers with no open full text (title, authors, year, venue, DOI, link)."""
    from .paper import missing_csv, missing_markdown, missing_papers

    s = store()
    d = out_dir or Path(str(s.path).replace(".slr.sqlite", "") + "_export")
    d.mkdir(parents=True, exist_ok=True)
    rows = missing_papers(s)
    (d / "missing_papers.md").write_text(missing_markdown(rows), encoding="utf-8")
    (d / "missing_papers.csv").write_text(missing_csv(rows), encoding="utf-8")
    out({"missing_papers": len(rows), "file": str(d / "missing_papers.md")})


@app.command("agenda")
def agenda_cmd(llm: bool = typer.Option(True, "--llm/--no-llm", help="Use the local model (Ollama) when it runs"),
               venues: Optional[Path] = typer.Option(None, help="Your own journal list (JSON like venues.json)"),
               out_file: Optional[Path] = typer.Option(None, "--out", help="Write the agenda as Markdown here")) -> None:
    """Rank the open gap cards into research directions for a Q1/Q2 paper (run `slr gap suggest` first)."""
    from .agenda import agenda_markdown, build_agenda

    s = store()
    if not s.scalar("SELECT count(*) FROM gap_card"):
        fail("no gap cards yet: run `slr gap suggest` first")
    a = build_agenda(s, backend=_llm_backend(llm), venues_path=venues, log=lambda m: typer.echo(m, err=True))
    md = agenda_markdown(a)
    if out_file:
        out_file.write_text(md, encoding="utf-8")
        typer.echo(f"written {out_file}", err=True)
    typer.echo(md)


# ------------------------------------------------------------------------------ claims

@claim_app.command("add")
def claim_add(text: str, evidence: str = typer.Option(..., help="comma-separated evidence ids"),
              section: Optional[str] = None) -> None:
    try:
        cid = CL.add_claim(store(), text, [int(x) for x in evidence.split(",") if x.strip()], section)
    except ValueError as e:
        fail(str(e))
    out(f"claim C{cid} added")


@claim_app.command("approve")
def claim_approve(claim_id: int, reviewer: str = typer.Option(...)) -> None:
    try:
        CL.approve_claim(store(), claim_id, reviewer)
    except ValueError as e:
        fail(str(e))
    out("approved")


# ------------------------------------------------------------------------------ gate + export

@gate_app.command("check")
def gate_check() -> None:
    res = GT.run_gate(store())
    for c in res["checks"]:
        typer.echo(f"[{'x' if c['passed'] else ' '}] {c['n']}. {c['check']}: {c['detail']}")
    typer.echo("SUBMISSION-READY" if res["submission_ready"] else "not submission-ready (drafts can still be exported)")


@gate_app.command("gold")
def gate_gold(file: Path) -> None:
    """Known-eligible papers (one DOI or title per line) for the search-recall check."""
    items = [ln.strip() for ln in file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    GT.meta_set(store(), "gold_set", items)
    out(f"{len(items)} gold papers recorded")


@export_app.command("all")
def export_all(out_dir: Path = typer.Argument(Path("slr_export"))) -> None:
    out(X.export_all(store(), out_dir))


@export_app.command("journal")
def export_journal(out_dir: Path = typer.Argument(Path("slr_export/journal"))) -> None:
    """Journal supplements: PRISMA 2020 checklist, characteristics table (LaTeX/Word/Markdown), traffic-light
    figure, per-database search appendix, data availability statement."""
    from .export.journal import export_journal as _ej

    out(_ej(store(), out_dir))


@export_app.command("bundle")
def export_bundle(zip_path: Path = typer.Argument(Path("slr_open_data.zip")), doi: Optional[str] = None) -> None:
    out(X.export_bundle(store(), zip_path, doi))


# ------------------------------------------------------------------------------ one-shot exploration

bench_app = typer.Typer(no_args_is_help=True, help="Accuracy benchmarks on public data.")
app.add_typer(bench_app, name="bench")


@bench_app.command("metadata")
def bench_metadata(n: int = typer.Option(20, help="PDFs per set."),
                   sets: str = typer.Option("arxiv,acl,plos", help="Comma-separated: arxiv, acl, plos."),
                   lookup: bool = typer.Option(True, "--lookup/--no-lookup", help="Also score the online check."),
                   cache: Path = typer.Option(Path(".bench_cache"), help="Where PDFs and references are cached."),
                   output: Optional[Path] = typer.Option(None, "-o", help="Write JSON results here.")) -> None:
    """Title/author/year/DOI/venue accuracy on public PDFs (arXiv, ACL Anthology, PLOS ONE)."""
    from .bench import metadata_markdown
    from .bench.metadata_bench import run

    res = run(cache, n, tuple(x.strip() for x in sets.split(",") if x.strip()), lookup,
              log=lambda m: typer.echo(m, err=True))
    if output:
        output.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    out(metadata_markdown(res))


@bench_app.command("screening")
def bench_screening(reviews: Optional[str] = typer.Option(None, help="Comma-separated SYNERGY dataset names."),
                    llm: bool = typer.Option(False, "--llm/--no-llm", help="Draft each protocol with the local model."),
                    workdir: Path = typer.Option(Path(".bench_cache/screening"), help="Scratch review databases."),
                    output: Optional[Path] = typer.Option(None, "-o", help="Write JSON results here.")) -> None:
    """Ranking (AUC, WSS@95) and suggestion recall against real reviews' decisions (SYNERGY+)."""
    from .bench import screening_markdown
    from .bench.screening_bench import DEFAULT_REVIEWS, run

    names = tuple(x.strip() for x in reviews.split(",")) if reviews else DEFAULT_REVIEWS
    res = run(names, _llm_backend(llm), workdir, log=lambda m: typer.echo(m, err=True))
    if output:
        output.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    out(screening_markdown(res))


@app.command()
def web(workspace: Path = typer.Option(Path("."), help="Folder holding the review databases (*.slr.sqlite)."),
        port: int = typer.Option(8765, help="Port on 127.0.0.1."),
        browser: bool = typer.Option(True, "--browser/--no-browser", help="Open the page in your browser.")) -> None:
    """Web interface: start a review from a topic or PDFs, screen papers, read the report (local only)."""
    from .web.app import serve

    typer.echo(f"SLR Assistant web interface on http://127.0.0.1:{port}/ (folder {workspace.resolve()}); Ctrl+C stops it",
               err=True)
    serve(workspace, port=port, open_browser=browser)


@app.command()
def auto(text: str = typer.Argument("", help="The review topic in plain words, e.g. \"fake news health detection\""),
         llm: bool = typer.Option(True, "--llm/--no-llm", help="Use the local model (Strata, else Ollama) when it runs."),
         max_results: int = typer.Option(100, "--max", help="Most records per source."),
         papers: int = typer.Option(60, "--papers", help="Most open-access papers to download and read."),
         expand_terms: bool = typer.Option(True, "--expand/--no-expand"),
         search: bool = typer.Option(True, "--search/--no-search",
                                     help="--no-search finishes an existing review without searching again."),
         year_from: Optional[int] = None, year_to: Optional[int] = None,
         pdf_dir: Optional[Path] = typer.Option(None, help="Default: <db name>_pdfs"),
         out_dir: Optional[Path] = typer.Option(None, help="Default: <db name>_export")) -> None:
    """The whole review in one run: protocol, search, screening suggestions, papers, checklist, gaps, agenda,
    report, and next_steps.md listing what a person still has to check."""
    from .auto import run_auto

    s = store()
    if search and not text.strip():
        fail("type a topic, or use --no-search to finish an existing review")
    base = str(s.path).replace(".slr.sqlite", "")
    res = run_auto(s, text, search=search, backend=_llm_backend(llm), pdf_dir=pdf_dir or Path(base + "_pdfs"),
                   out_dir=out_dir or Path(base + "_export"), max_per_source=max_results, max_papers=papers,
                   expand_terms=expand_terms, year_from=year_from, year_to=year_to,
                   log=lambda m: typer.echo(m, err=True))
    out(res)


@app.command()
def topic(text: str = typer.Argument(..., help="The review topic in plain words, e.g. \"fake review detection\""),
          llm: bool = typer.Option(True, "--llm/--no-llm", help="Let the local model draft the protocol and propose terms."),
          model: Optional[str] = typer.Option(None, help="Ollama model (default SLR_LLM_MODEL or qwen3.5:9b)."),
          expand_terms: bool = typer.Option(True, "--expand/--no-expand", help="Expand and validate search terms first."),
          max_results: int = typer.Option(100, "--max", help="Most records per source."),
          year_from: Optional[int] = None, year_to: Optional[int] = None,
          semantic: bool = typer.Option(True, help="Also run OpenAlex semantic search per research question."),
          out_dir: Path = typer.Option(Path("slr_export"), help="Where to write the report.")) -> None:
    """Live search from a topic: draft protocol -> expand terms -> search 3 databases -> dedup -> rank -> report."""
    from .topic import run_topic

    s = store()
    backend = None
    if llm:
        from .llm.backend import make_backend

        backend = make_backend(model, log=lambda m: typer.secho(m, fg=typer.colors.YELLOW, err=True))
    try:
        res = run_topic(s, text, backend=backend, expand_terms=expand_terms, max_per_source=max_results,
                        year_from=year_from, year_to=year_to, semantic=semantic, out_dir=str(out_dir),
                        log=lambda m: typer.echo(m, err=True))
    except P.ProtocolError as e:
        fail(str(e))
    out(res)


@app.command()
def explore(pdf_dir: Path, protocol_file: Path, out_dir: Path = typer.Option(Path("slr_export")),
            llm: Optional[str] = None, ocr: bool = False,
            lookup: bool = typer.Option(None, "--lookup/--no-lookup",
                                        help="Check title/DOI/year/venue online. Default on unless SLR_OFFLINE is set.")
            ) -> None:
    """Exploration run on local PDFs: ingest -> extract -> appraise -> rank -> export, in one command."""
    from .extract.pipeline import extract_report
    from .llm.backend import make_backend

    s = store()
    if not s.project():
        s.init_project(protocol_file.stem, Mode.EXPLORATION.value)
    if P.latest_version(s) is None:
        P.save_protocol(s, Protocol(**json.loads(protocol_file.read_text(encoding="utf-8"))))
    backend = make_backend(llm, log=lambda m: typer.secho(m, fg=typer.colors.YELLOW, err=True)) if llm else None
    summary = []
    use_lookup = _lookup_default() if lookup is None else lookup
    client = _client() if use_lookup else None
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        try:
            r = _add_pdf(s, pdf, None, None, None, None, ocr, use_lookup, client)
            st = extract_report(s, r["report_id"], backend)
            summary.append({"pdf": pdf.name, "report_id": r["report_id"], "title": r["title"], "year": r["year"],
                            "doi": r["doi"], **{k: v for k, v in st.items() if k != "llm"}})
        except Exception as e:  # one broken PDF must not stop the run
            summary.append({"pdf": pdf.name, "error": str(e)[:300]})
    for sid in [r["study_id"] for r in s.query("SELECT DISTINCT study_id FROM evidence")]:
        A.auto_appraise(s, sid)
    R.rank_all(s)
    paths = X.export_all(s, out_dir)
    out({"papers": summary, "report": paths["report.html"]})


if __name__ == "__main__":
    app()
