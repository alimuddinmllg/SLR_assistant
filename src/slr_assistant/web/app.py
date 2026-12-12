"""Local web interface: start a review from a topic or PDFs, screen papers, read the report.

    slr web                 # serves http://127.0.0.1:8765 for the reviews in the current folder

Every review is one ``*.slr.sqlite`` file in the workspace folder, the same file the CLI uses,
so you can switch between browser and command line at any time. Long steps (searching,
reading PDFs) run as background jobs whose log the page shows while they run.

The server only answers on the loopback interface and rejects requests whose Host or Origin
is not local, so other web pages in your browser cannot drive it.
"""

from __future__ import annotations

import json
import re
import threading
import traceback
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import __version__
from .. import protocol as P
from .. import ranking as R
from .. import screening as S
from ..db import Store
from ..models import Decision, Mode, Protocol, ScreeningStage

TEMPLATES = Path(__file__).parent / "templates"
SUFFIX = ".slr.sqlite"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1", "testserver"}
# drafts, their refined versions and the verify / audit / journal reports
DRAFT_FILE = (r"(paper_draft|direction\d{1,2}_draft)(_refined)?(\.(docx|md|tex|bib)|_evidence_sheet\.csv|_verify\.md|"
              r"_changes\.csv|_audit\.(md|csv)|_journal_check\.md)|direction\d{1,2}_evidence_sheet\.csv")
EXPORT_FILES = {"report.html", "slr_matrix.csv", "included.bib", "synthesis.md", "search_log.md", "prisma_flow.svg",
                "prisma_counts.json", "ai_use_statement.txt", "gate.json", "research_agenda.md",
                # journal supplements (export/journal.py)
                "prisma_2020_checklist.md", "characteristics.tex", "characteristics.md", "characteristics.csv",
                "characteristics.docx", "appraisal_traffic_light.svg", "search_appendix.md", "data_availability.txt",
                # SLR paper draft (paper.py) and the hand-search list
                "paper_draft.md", "paper_draft.tex", "paper_draft.bib", "paper_draft.docx", "paper_evidence_sheet.csv",
                "missing_papers.md", "missing_papers.csv", "next_steps.md"}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:60] or "review"


class Job:
    def __init__(self, kind: str, review: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.review = kind, review
        self.status = "running"
        self.log: list[str] = []
        self.result: Any = None
        self.error: str | None = None
        self.started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def write(self, msg: str) -> None:
        self.log.append(f"{datetime.now().strftime('%H:%M:%S')}  {msg}")

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "review": self.review, "status": self.status, "log": self.log[-400:],
                "error": self.error, "started": self.started,
                "result": self.result if isinstance(self.result, dict) else None}


class Workspace:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def db_path(self, name: str) -> Path:
        if slugify(name) != name:
            raise HTTPException(404, "no such review")
        return self.root / f"{name}{SUFFIX}"

    def open(self, name: str) -> Store:
        p = self.db_path(name)
        if not p.exists():
            raise HTTPException(404, f"no review named {name!r}")
        return Store(p)

    def export_dir(self, name: str) -> Path:
        return self.root / f"{name}_export"

    def pdf_dir(self, name: str) -> Path:
        return self.root / f"{name}_pdfs"

    def reviews(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.root.glob(f"*{SUFFIX}"), key=lambda x: x.stat().st_mtime, reverse=True):
            name = p.name[: -len(SUFFIX)]
            if slugify(name) != name:
                continue
            try:
                s = Store(p)
                try:
                    proj = s.project() or {}
                    n = s.scalar("SELECT count(*) FROM report") or 0
                    decided = s.scalar("SELECT count(DISTINCT report_id) FROM screening WHERE is_suggestion=0 "
                                       "AND stage='title_abstract'") or 0
                    lv = P.latest_version(s)
                    title = (lv or {}).get("content", {}).get("title") if lv else None
                finally:
                    s.close()
            except Exception as e:  # unreadable file: show it, do not crash the page
                out.append({"name": name, "error": str(e)[:200]})
                continue
            out.append({"name": name, "title": title or proj.get("name") or name, "mode": proj.get("mode"), "reports": n,
                        "screened": decided, "modified": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")})
        return out


def _json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def review_summary(s: Store) -> dict[str, Any]:
    lv = P.latest_version(s)
    proto = Protocol(**lv["content"]) if lv else None
    counts = {
        "records": s.scalar("SELECT count(*) FROM record") or 0,
        "reports": s.scalar("SELECT count(*) FROM report") or 0,
        "studies": s.scalar("SELECT count(*) FROM study") or 0,
        "pdfs": s.scalar("SELECT count(DISTINCT report_id) FROM document") or 0,
        "evidence": s.scalar("SELECT count(*) FROM evidence") or 0,
    }
    ta = S.stage_summary(s, ScreeningStage.TITLE_ABSTRACT.value)
    screening = {k: len(v) for k, v in ta.items() if isinstance(v, list)}
    searches = s.query("SELECT source, kind, status, n_results, executed_at, error FROM search_run ORDER BY id DESC LIMIT 30")
    return {"project": s.project() or {}, "protocol": proto, "protocol_version": lv, "counts": counts,
            "screening": screening, "searches": searches, "top": R.ranked(s, "relevance", 0, limit=10)}


def screening_rows(s: Store, stage: str, show: str, rq: int = 0) -> list[dict[str, Any]]:
    rel = {r["id"]: r for r in R.ranked(s, "relevance", rq)}
    rows = []
    for rep in s.query("SELECT id, title, year, venue, pub_type, authors, abstract, doi, arxiv_id, url FROM report"):
        human, why = S.final_decision(s, rep["id"], stage)
        sug = s.one("SELECT decision, reason FROM screening WHERE report_id=? AND stage=? AND is_suggestion=1 "
                    "ORDER BY id DESC LIMIT 1", (rep["id"], stage))
        mine = s.query("SELECT reviewer, decision, reason FROM screening WHERE report_id=? AND stage=? AND is_suggestion=0 "
                       "ORDER BY id", (rep["id"], stage))
        r = rel.get(rep["id"], {})
        authors = _json(rep["authors"]) or []
        row = {**rep, "authors": authors if isinstance(authors, list) else [str(authors)],
               "relevance": r.get("score"), "reasons": _json(r.get("reasons")) or [],
               "suggestion": sug["decision"] if sug else None, "suggestion_reason": sug["reason"] if sug else None,
               "decision": human, "decision_reason": why, "votes": mine,
               "has_pdf": bool(s.scalar("SELECT 1 FROM document WHERE report_id=? LIMIT 1", (rep["id"],)))}
        if show == "pending" and human != "pending":
            continue
        if show in ("include", "exclude", "unclear", "conflict") and human != show:
            continue
        rows.append(row)
    rows.sort(key=lambda x: (x["relevance"] is None, -(x["relevance"] or 0), -(x["year"] or 0)))
    return rows


# ------------------------------------------------------------------------------ jobs


def _job_topic(ws: Workspace, job: Job, topic: str, opts: dict[str, Any],
               backend_factory: Callable[[], Any], client_factory: Callable[[], Any]) -> None:
    from ..topic import run_topic

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory() if opts.get("llm") else None
        if opts.get("llm") and backend is None:
            job.write("local model not reachable: drafting the protocol with rules")
        job.result = run_topic(s, topic, backend=backend, client=client_factory(), expand_terms=opts.get("expand", True),
                               max_per_source=int(opts.get("max", 100)), year_from=opts.get("year_from"),
                               year_to=opts.get("year_to"), semantic=opts.get("semantic", True),
                               out_dir=str(ws.export_dir(job.review)), log=job.write)
    finally:
        s.close()


def _job_auto(ws: Workspace, job: Job, topic: str, opts: dict[str, Any],
              backend_factory: Callable[[], Any], client_factory: Callable[[], Any]) -> None:
    from ..auto import run_auto

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory() if opts.get("llm") else None
        job.write("local model: " + backend.name if backend else "no local model: rules only")
        job.result = run_auto(s, topic, backend=backend, client=client_factory(), pdf_dir=ws.pdf_dir(job.review),
                              out_dir=ws.export_dir(job.review), max_per_source=int(opts.get("max", 100)),
                              max_papers=int(opts.get("max_papers", 60)), expand_terms=opts.get("expand", True),
                              year_from=opts.get("year_from"), year_to=opts.get("year_to"),
                              search=opts.get("search", True), log=job.write)
    finally:
        s.close()


def _polish(s: Store, out: Path, stem: str, backend: Any, job: Job) -> dict[str, Any] | None:
    """One click: after writing a draft, refine it with the author's writing rules (each edit verified in code)
    and audit its claims. A failure here never loses the draft itself."""
    if backend is None:
        job.write("no local model: the draft was not polished (start Strata or Ollama, then use Polish and check)")
        return None
    from ..refine import run

    job.write("polishing the draft with your writing rules (AWR v4.2.1 Compact + modules), then auditing the claims")
    try:
        res = run(s, out, stem, backend, ("refine", "audit"), log=job.write)
    except Exception as e:  # noqa: BLE001 - the unpolished draft is still there
        job.write(f"could not polish the draft ({str(e)[:150]}); the unpolished draft is ready below")
        return None
    r = res.get("refine", {})
    a = res.get("audit", {})
    job.write(f"polished: {r.get('edited', 0)} sentence groups edited, {r.get('kept_as_drafted', 0)} kept as drafted "
              f"(see the verify report); claims: {a.get('supported', 0)} supported, {a.get('partial', 0)} partial, "
              f"{a.get('contradicted', 0)} contradicted, {a.get('unverified', 0)} unverified")
    return {"stem": f"{stem}_refined", **{k: v for k, v in res.items() if k in ("refine", "audit")}}


def _job_paper(ws: Workspace, job: Job, backend_factory: Callable[[], Any], client_factory: Callable[[], Any]) -> None:
    from ..paper import write_paper

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory()
        job.write("local model: " + backend.name if backend else
                  "no local model running: the draft will hold only the facts from the database")
        job.result = write_paper(s, ws.export_dir(job.review), backend, log=job.write)
        job.result["polish"] = _polish(s, ws.export_dir(job.review), "paper_draft", backend, job)
        job.write("done: download the draft below")
    finally:
        s.close()


def _job_direction(ws: Workspace, job: Job, n: int, backend_factory: Callable[[], Any],
                   client_factory: Callable[[], Any]) -> None:
    from ..direction_paper import write_direction_paper

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory()
        job.write("local model: " + backend.name if backend else
                  "no local model running: the draft will hold only the plan and placeholders")
        job.result = write_direction_paper(s, ws.export_dir(job.review), n, backend, log=job.write)
        job.result["polish"] = _polish(s, ws.export_dir(job.review), f"direction{n}_draft", backend, job)
        job.write("done: download the draft below")
    finally:
        s.close()


def _job_refine(ws: Workspace, job: Job, stem: str, steps: tuple[str, ...], venue: str, article_type: str, url: str,
                backend_factory: Callable[[], Any], client_factory: Callable[[], Any]) -> None:
    from ..refine import run

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory()
        job.write("local model: " + backend.name if backend else "no local model running")
        job.result = run(s, ws.export_dir(job.review), stem, backend, steps, venue or None, article_type or
                         "research article", url or None, client_factory() if url else None, log=job.write)
        job.write("done: download the results below")
    finally:
        s.close()


def _job_pdfs(ws: Workspace, job: Job, topic: str | None, files: list[Path], opts: dict[str, Any],
              backend_factory: Callable[[], Any], client_factory: Callable[[], Any]) -> None:
    from .. import appraisal as A
    from ..cli import _add_pdf
    from ..export.report import export_all
    from ..extract.pipeline import extract_report
    from ..topic import draft_protocol

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory() if opts.get("llm") else None
        if not s.project():
            s.init_project(topic or job.review, Mode.EXPLORATION.value)
        if P.latest_version(s) is None:
            job.write("drafting the protocol")
            proto, by = draft_protocol(topic or job.review.replace("_", " "), backend, log=job.write)
            P.save_protocol(s, proto, note=f"drafted from topic by {by}")
        client = client_factory() if opts.get("lookup", True) else None
        papers = []
        for f in files:
            job.write(f"reading {f.name}")
            try:
                r = _add_pdf(s, f, None, None, None, None, False, client is not None, client)
                st = extract_report(s, r["report_id"], backend if opts.get("llm_extract") else None)
                papers.append({"pdf": f.name, "title": r["title"], "year": r["year"], "doi": r["doi"],
                               "evidence": st.get("evidence")})
                job.write(f"  {r['title'][:90]} ({r['year'] or 'year?'})")
            except Exception as e:
                papers.append({"pdf": f.name, "error": str(e)[:300]})
                job.write(f"  failed: {str(e)[:150]}")
        for sid in [r["study_id"] for r in s.query("SELECT DISTINCT study_id FROM evidence")]:
            A.auto_appraise(s, sid)
        job.write("ranking and suggesting screening decisions")
        R.rank_all(s)
        S.suggest(s)
        job.write("writing the report")
        export_all(s, ws.export_dir(job.review))
        job.result = {"papers": papers}
    finally:
        s.close()


def _job_fetch(ws: Workspace, job: Job, limit: int, backend_factory: Callable[[], Any],
               client_factory: Callable[[], Any]) -> None:
    from ..export.journal import export_journal
    from ..export.report import export_all
    from ..fetch import fetch_and_read
    from ..gaps import suggest_gaps

    s = Store(ws.db_path(job.review))
    try:
        job.write(f"fetching up to {limit} open-access PDFs (most relevant first)")
        res = fetch_and_read(s, ws.pdf_dir(job.review), client_factory(), limit=limit, log=job.write)
        job.write(f"read {len(res['read'])}, could not get {len(res['failed'])}")
        if res["read"]:
            job.write("finding research gaps")
            suggest_gaps(s, log=job.write, backend=backend_factory(), refresh=True)
        job.write("writing the report")
        export_all(s, ws.export_dir(job.review))
        export_journal(s, ws.export_dir(job.review))
        job.result = res
    finally:
        s.close()


def _job_gaps(ws: Workspace, job: Job, backend_factory: Callable[[], Any], client_factory: Callable[[], Any]) -> None:
    from ..export.report import export_all
    from ..gaps import suggest_gaps

    s = Store(ws.db_path(job.review))
    try:
        backend = backend_factory()
        job.write("using the local model " + backend.name if backend else
                  "local model not running: using rules only (start Strata or Ollama for richer gaps)")
        ids = suggest_gaps(s, log=job.write, backend=backend, refresh=True)
        job.write(f"{len(ids)} gap cards written; now ranking them into a research agenda")
        from ..agenda import build_agenda

        build_agenda(s, backend=backend, log=job.write)
        job.write("done: open Findings & checklist to read the gaps and the agenda")
        export_all(s, ws.export_dir(job.review))
        job.result = {"gap_ids": ids, "findings": f"/r/{job.review}/findings#gaps"}
    finally:
        s.close()


def _default_backend() -> Any:
    from ..llm.backend import make_backend

    return make_backend()


def _default_client() -> Any:
    from ..search.http import PoliteClient

    return PoliteClient()


# ------------------------------------------------------------------------------ app


def create_app(workspace: str | Path = ".", backend_factory: Callable[[], Any] | None = None,
               client_factory: Callable[[], Any] | None = None, run_jobs_inline: bool = False) -> FastAPI:
    ws = Workspace(Path(workspace))
    backend_factory = backend_factory or _default_backend
    client_factory = client_factory or _default_client
    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html", "j2"]))
    env.globals["version"] = __version__
    jobs: dict[str, Job] = {}
    lock = threading.Lock()
    app = FastAPI(title="SLR Assistant", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.workspace = ws
    app.state.jobs = jobs

    @app.middleware("http")
    async def local_only(request: Request, call_next: Any) -> Response:
        host = (request.headers.get("host") or "").rsplit(":", 1)[0] if not (request.headers.get("host") or "").startswith("[") \
            else (request.headers.get("host") or "").split("]")[0] + "]"
        if host not in LOCAL_HOSTS:
            return Response("forbidden host", status_code=403)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin and re.sub(r"^https?://", "", origin).rsplit(":", 1)[0] not in LOCAL_HOSTS:
                return Response("forbidden origin", status_code=403)
        resp: Response = await call_next(request)
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        return resp

    def render(template: str, /, **ctx: Any) -> HTMLResponse:
        return HTMLResponse(env.get_template(template).render(**ctx))

    def start(job: Job, fn: Callable[..., None], *args: Any) -> None:
        def run() -> None:
            try:
                fn(ws, job, *args, backend_factory, client_factory)
                job.status = "done"
                job.write("finished")
            except Exception as e:
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                job.write("failed: " + job.error)
                job.log.extend(traceback.format_exc().splitlines()[-6:])
        with lock:
            running = [j for j in jobs.values() if j.review == job.review and j.status == "running"]
            if running:
                raise HTTPException(409, f"a job is already running for {job.review}")
            jobs[job.id] = job
        if run_jobs_inline:
            run()
        else:
            threading.Thread(target=run, name=f"slr-job-{job.id}", daemon=True).start()

    def new_name(name: str, topic: str) -> str:
        n = slugify(name or topic)
        if ws.db_path(n).exists():
            raise HTTPException(409, f"a review named {n!r} already exists; pick another name")
        return n

    status_cache: dict[str, Any] = {}

    def model_status() -> dict[str, Any]:
        """Which local model the jobs will use, checked at most every 30 s."""
        import time

        if status_cache.get("at", 0) > time.time() - 30:
            return status_cache["v"]
        notes: list[str] = []
        try:
            from ..llm.backend import make_backend

            # the home page never waits: it starts Strata if needed and says so
            b = make_backend(log=notes.append, wait=0) if backend_factory is _default_backend else backend_factory()
        except Exception as e:  # noqa: BLE001
            b, notes = None, [str(e)[:200]]
        v = {"name": getattr(b, "name", None), "note": "; ".join(n.removeprefix("note: ") for n in notes)}
        status_cache.update(at=time.time(), v=v)
        return v

    # ---------------------------------------------------------------- pages

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return render("index.html.j2", active="reviews", reviews=ws.reviews(), workspace=str(ws.root),
                      llm=model_status(),
                      jobs=sorted((j.as_dict() for j in jobs.values()), key=lambda j: j["started"], reverse=True)[:10])

    @app.post("/reviews/topic")
    def new_topic(topic: str = Form(...), name: str = Form(""), llm: bool = Form(False), expand: bool = Form(False),
                  semantic: bool = Form(False), max_results: int = Form(100), year_from: str = Form(""),
                  year_to: str = Form(""), full: bool = Form(False), max_papers: int = Form(60)) -> RedirectResponse:
        topic = topic.strip()
        if len(topic) < 3:
            raise HTTPException(400, "type a topic")
        n = new_name(name, topic)
        opts = {"llm": llm, "expand": expand, "semantic": semantic, "max": max(10, min(max_results, 1000)),
                "year_from": int(year_from) if year_from.strip().isdigit() else None,
                "year_to": int(year_to) if year_to.strip().isdigit() else None}
        if full:
            opts["max_papers"] = max(5, min(max_papers, 300))
            job = Job("auto", n)
            start(job, _job_auto, topic, opts)
            return RedirectResponse(f"/jobs/{job.id}", status_code=303)
        job = Job("topic", n)
        start(job, _job_topic, topic, opts)
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.post("/reviews/pdfs")
    async def new_pdfs(files: list[UploadFile] = File(...), name: str = Form(""), topic: str = Form(""),
                       review: str = Form(""), llm: bool = Form(False), lookup: bool = Form(False)) -> RedirectResponse:
        n = slugify(review) if review else new_name(name, topic or "pdf review")
        if review and not ws.db_path(n).exists():
            raise HTTPException(404, f"no review named {n!r}")
        d = ws.pdf_dir(n)
        d.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in files:
            fname = Path(f.filename or "").name
            if not fname.lower().endswith(".pdf"):
                continue
            data = await f.read()
            if not data.startswith(b"%PDF"):
                continue
            target = d / (re.sub(r"[^\w.\- ()+,]", "_", fname)[:150])
            target.write_bytes(data)
            saved.append(target)
        if not saved:
            raise HTTPException(400, "no PDF files in the upload")
        job = Job("pdfs", n)
        start(job, _job_pdfs, topic.strip() or None, saved, {"llm": llm, "lookup": lookup})
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.get("/jobs/{job_id}", response_class=HTMLResponse)
    def job_page(job_id: str) -> HTMLResponse:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job (the server was restarted?)")
        return render("job.html.j2", job=job.as_dict(), name=job.review)

    @app.get("/api/jobs/{job_id}")
    def job_api(job_id: str) -> JSONResponse:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return JSONResponse(job.as_dict())

    @app.get("/r/{name}", response_class=HTMLResponse)
    def review_page(name: str) -> HTMLResponse:
        s = ws.open(name)
        try:
            summary = review_summary(s)
        finally:
            s.close()
        running = [j.as_dict() for j in jobs.values() if j.review == name and j.status == "running"]
        has_report = (ws.export_dir(name) / "report.html").exists()
        from ..refine import drafts

        return render("review.html.j2", active="overview", name=name, s=summary, running=running, has_report=has_report,
                      drafts=drafts(ws.export_dir(name)) if ws.export_dir(name).exists() else [],
                      has_journal=(ws.export_dir(name) / "prisma_2020_checklist.md").exists())

    @app.get("/r/{name}/screen", response_class=HTMLResponse)
    def screen_page(name: str, stage: str = "title_abstract", show: str = "all", rq: int = 0) -> HTMLResponse:
        if stage not in [x.value for x in ScreeningStage]:
            raise HTTPException(400, "unknown stage")
        s = ws.open(name)
        try:
            summary = review_summary(s)
            rows = screening_rows(s, stage, show, rq)
            counts = {k: len(v) for k, v in S.stage_summary(s, stage).items() if isinstance(v, list)}
        finally:
            s.close()
        return render("screen.html.j2", active="screen", name=name, rows=rows, stage=stage, show=show, rq=rq, counts=counts,
                      protocol=summary["protocol"], decisions=[d.value for d in Decision])

    @app.post("/api/r/{name}/decide")
    async def decide(name: str, request: Request) -> JSONResponse:
        body = await request.json()
        reviewer = str(body.get("reviewer") or "").strip()
        if not reviewer:
            raise HTTPException(400, "enter your reviewer name first")
        s = ws.open(name)
        try:
            S.decide(s, int(body["report_id"]), str(body["decision"]), reviewer, (body.get("reason") or None),
                     str(body.get("stage") or ScreeningStage.TITLE_ABSTRACT.value))
            d, why = S.final_decision(s, int(body["report_id"]), str(body.get("stage") or "title_abstract"))
            counts = {k: len(v) for k, v in S.stage_summary(s, str(body.get("stage") or "title_abstract")).items()
                      if isinstance(v, list)}
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e)) from e
        finally:
            s.close()
        return JSONResponse({"decision": d, "reason": why, "counts": counts})

    @app.get("/r/{name}/protocol", response_class=HTMLResponse)
    def protocol_page(name: str, error: str = "") -> HTMLResponse:
        s = ws.open(name)
        try:
            lv = P.latest_version(s)
        finally:
            s.close()
        text = json.dumps(lv["content"], indent=2, ensure_ascii=False) if lv else ""
        return render("protocol.html.j2", active="protocol", name=name, version=lv, text=text, error=error)

    @app.post("/r/{name}/protocol")
    def protocol_save(name: str, content: str = Form(...), note: str = Form("")) -> Response:
        s = ws.open(name)
        try:
            proto = Protocol(**json.loads(content))
            P.save_protocol(s, proto, note=note.strip() or "edited in the web interface")
        except Exception as e:
            lv = P.latest_version(s)
            s.close()
            return render("protocol.html.j2", active="protocol", name=name, version=lv, text=content, error=str(e)[:500])
        s.close()
        return RedirectResponse(f"/r/{name}", status_code=303)

    @app.post("/r/{name}/rank")
    def rerank(name: str) -> RedirectResponse:
        s = ws.open(name)
        try:
            R.rank_all(s)
            S.suggest(s)
        finally:
            s.close()
        return RedirectResponse(f"/r/{name}/screen", status_code=303)

    @app.post("/r/{name}/report")
    def build_report(name: str) -> RedirectResponse:
        from ..export.journal import export_journal
        from ..export.report import export_all

        s = ws.open(name)
        try:
            export_all(s, ws.export_dir(name))
            export_journal(s, ws.export_dir(name))
        finally:
            s.close()
        return RedirectResponse(f"/r/{name}/report", status_code=303)

    def report_with_menu(name: str, p: Path) -> HTMLResponse:
        """The exported report, served with the app's menu on top so every page links back."""
        bar = env.get_template("menu_bar.html.j2").render(name=name)
        html = p.read_text(encoding="utf-8")
        html = re.sub(r"<body([^>]*)>", lambda m: f"<body{m.group(1)}>" + bar, html, count=1)
        # mark the research directions so the menu script can add a draft button, also in reports built before
        # the template carried the mark
        i = html.find('<h2 id="agenda">')
        if i >= 0:
            j = html.find("<h2", i + 5)
            j = len(html) if j < 0 else j
            part = re.sub(r'<div class="card"><b>(\d+)\. ', r'<div class="card" data-direction="\1"><b>\1. ',
                          html[i:j])
            html = html[:i] + part + html[j:]
        return HTMLResponse(html)

    @app.get("/r/{name}/report", response_class=HTMLResponse)
    def view_report(name: str) -> Response:
        ws.db_path(name)
        p = ws.export_dir(name) / "report.html"
        if not p.exists():
            return build_report(name)
        return report_with_menu(name, p)

    @app.get("/r/{name}/files/{fname}")
    def export_file(name: str, fname: str) -> Response:
        ws.db_path(name)  # validates the name
        if fname not in EXPORT_FILES and not re.fullmatch(DRAFT_FILE, fname):
            raise HTTPException(404, "not an export file")
        p = ws.export_dir(name) / fname
        if not p.exists():
            raise HTTPException(404, "not exported yet: press 'Build report' first")
        if fname == "report.html":
            return report_with_menu(name, p)
        return FileResponse(p)

    # ---------------------------------------------------------------- findings, per-study checklist

    @app.get("/r/{name}/findings", response_class=HTMLResponse)
    def findings_page(name: str) -> HTMLResponse:
        from ..appraisal import critical_questions, final_ratings
        from ..compare import comparison_blocks, conflicts
        from ..export.prisma import flow_counts
        from ..export.report import _included_study_ids, _primary_report, review_status
        from ..gaps import opportunity_map
        from ..models import APPRAISAL_ASPECTS

        s = ws.open(name)
        try:
            sids = _included_study_ids(s)
            studies = []
            for sid in sids:
                rep = _primary_report(s, sid)
                studies.append({"study_id": sid, "title": rep.get("title"), "year": rep.get("year"),
                                "venue": rep.get("venue"), "ratings": final_ratings(s, sid),
                                "n_metrics": s.scalar("SELECT count(*) FROM evidence WHERE study_id=? AND kind='metric' "
                                                      "AND status IN ('auto_verified','human_confirmed')", (sid,))})
            blocks = comparison_blocks(s, sids)
            for b in blocks:
                b["entries"] = [e for i in b["evidence_ids"] if (e := s.get("evidence", i))]
            gaps = s.query("SELECT * FROM gap_card ORDER BY id")
            gap_evidence = {i: e for g in gaps for i in (g["detail"] or {}).get("evidence_ids") or []
                            if (e := s.get("evidence", i))}
            from ..research_gaps import statements

            titles = {r["study_id"]: r["title"] for r in s.query("SELECT study_id, title FROM report")}
            open_by_study = [{"study_id": sid, "title": titles.get(sid), "quotes": items}
                             for sid, items in sorted(statements(s).items(), key=lambda kv: -len(kv[1]))]
            from ..agenda import current_agenda, gap_matrix

            ctx = {"agenda": current_agenda(s), "matrix": gap_matrix(s), "st": review_status(s, flow_counts(s), len(sids), len(gaps)), "studies": studies, "blocks": blocks,
                   "conflicts": conflicts(s), "gaps": gaps, "gap_evidence": gap_evidence, "open_by_study": open_by_study, "opp": opportunity_map(s),
                   "checklist": critical_questions(s), "aspects": APPRAISAL_ASPECTS,
                   "title": P.current_protocol(s).title if P.latest_version(s) else name,
                   "no_resources": bool(P.latest_version(s)) and not P.current_protocol(s).project_resources}
        finally:
            s.close()
        quadrants = [("pursue_now", "Pursue now", "strong gap, feasible with your resources"),
                     ("quick_win", "Quick win", "smaller gap, easy to test"),
                     ("partner_or_fund", "Partner or fund", "strong gap, needs data or compute you lack"),
                     ("not_investigated", "Not investigated", "run slr gap investigate"),
                     ("skip", "Skip", "weak, answered or rejected")]
        running = [j.as_dict() for j in jobs.values() if j.review == name and j.status == "running"]
        return render("findings.html.j2", active="findings", name=name, quadrants=quadrants, running=running, **ctx)

    @app.get("/r/{name}/study/{sid}", response_class=HTMLResponse)
    def study_page(name: str, sid: int) -> HTMLResponse:
        from ..appraisal import critical_questions
        from ..export.report import _included_study_ids, _primary_report
        from ..models import Rating

        s = ws.open(name)
        try:
            rep = _primary_report(s, sid)
            if not rep:
                raise HTTPException(404, "no such study")
            checklist = critical_questions(s, sid)
            ids = {i for c in checklist for i in c["evidence_ids"]}
            evidence = {i: e for i in ids if (e := s.get("evidence", i))}
            metrics = s.query("SELECT * FROM evidence WHERE study_id=? AND kind='metric' AND status IN "
                              "('auto_verified','human_confirmed') ORDER BY page, id", (sid,))
            has_text = bool(s.scalar("SELECT count(*) FROM document d JOIN report r ON r.id=d.report_id "
                                     "WHERE r.study_id=?", (sid,)))
            order = _included_study_ids(s)
        finally:
            s.close()
        i = order.index(sid) if sid in order else -1
        return render("study.html.j2", active="findings", name=name, sid=sid, rep=rep, checklist=checklist,
                      evidence=evidence, metrics=metrics, has_text=has_text, ratings=[r.value for r in Rating],
                      prev_sid=order[i - 1] if i > 0 else None,
                      next_sid=order[i + 1] if 0 <= i < len(order) - 1 else None)

    @app.post("/r/{name}/study/{sid}/rate")
    def study_rate(name: str, sid: int, aspect: str = Form(...), rating: str = Form(...), reviewer: str = Form(...),
                   rationale: str = Form(""), evidence: str = Form("")) -> RedirectResponse:
        from ..appraisal import rate

        ids = [int(x) for x in re.findall(r"\d+", evidence)]
        s = ws.open(name)
        try:
            rate(s, sid, aspect, rating, reviewer.strip(), rationale.strip(), ids)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        finally:
            s.close()
        return RedirectResponse(f"/r/{name}/study/{sid}#{aspect}", status_code=303)

    @app.post("/r/{name}/fetch")
    def fetch_pdfs(name: str, limit: int = Form(10)) -> RedirectResponse:
        ws.db_path(name)
        job = Job("fetch-pdfs", name)
        start(job, _job_fetch, max(1, min(limit, 50)))
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.post("/r/{name}/auto")
    def finish_review(name: str, max_papers: int = Form(60)) -> RedirectResponse:
        ws.db_path(name)
        job = Job("auto", name)
        start(job, _job_auto, "", {"llm": True, "search": False, "max_papers": max(5, min(max_papers, 300))})
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.post("/r/{name}/paper")
    def paper_draft(name: str) -> RedirectResponse:
        ws.db_path(name)
        job = Job("paper", name)
        start(job, _job_paper)
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.post("/r/{name}/direction/{n}/paper")
    def direction_paper(name: str, n: int) -> RedirectResponse:
        ws.db_path(name)
        if not 1 <= n <= 50:
            raise HTTPException(404, "no such direction")
        job = Job("direction-paper", name)
        job.result = {"direction": n}
        start(job, _job_direction, n)
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.post("/r/{name}/refine")
    def refine_draft(name: str, draft: str = Form("paper_draft"), do_refine: bool = Form(False),
                     do_audit: bool = Form(False), venue: str = Form(""), article_type: str = Form("research article"),
                     url: str = Form("")) -> RedirectResponse:
        ws.db_path(name)
        if not re.fullmatch(r"paper_draft|direction\d{1,2}_draft", draft):
            raise HTTPException(400, "unknown draft")
        url = url.strip()
        if url and not re.match(r"https?://", url):
            raise HTTPException(400, "the guidelines link must start with http:// or https://")
        steps = tuple(x for x, on in (("refine", do_refine), ("audit", do_audit), ("journal", bool(venue.strip())))
                      if on)
        if not steps:
            raise HTTPException(400, "pick at least one step")
        job = Job("refine", name)
        job.result = {"draft": draft, "steps": list(steps)}
        start(job, _job_refine, draft, steps, venue.strip()[:200], article_type.strip()[:80], url[:500])
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.post("/r/{name}/gaps/suggest")
    def gaps_suggest(name: str) -> RedirectResponse:
        ws.db_path(name)
        job = Job("find-gaps", name)
        start(job, _job_gaps)
        return RedirectResponse(f"/jobs/{job.id}", status_code=303)

    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    return app


def serve(workspace: str | Path = ".", host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the web interface only listens on this computer (127.0.0.1)")
    app = create_app(workspace)

    def warm_up() -> None:  # start Strata now (like Ollama, it just runs), so it has loaded by the first job
        from ..llm.backend import make_backend

        make_backend(wait=0)

    threading.Thread(target=warm_up, daemon=True).start()
    if open_browser:
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
