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
EXPORT_FILES = {"report.html", "slr_matrix.csv", "included.bib", "synthesis.md", "search_log.md", "prisma_flow.svg",
                "prisma_counts.json", "ai_use_statement.txt", "gate.json",
                # journal supplements (export/journal.py)
                "prisma_2020_checklist.md", "characteristics.tex", "characteristics.md", "characteristics.csv",
                "characteristics.docx", "appraisal_traffic_light.svg", "search_appendix.md", "data_availability.txt"}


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
                "error": self.error, "started": self.started}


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


def _default_backend() -> Any:
    from ..llm.backend import OllamaBackend

    b = OllamaBackend()
    return b if b.available() else None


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

    # ---------------------------------------------------------------- pages

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return render("index.html.j2", reviews=ws.reviews(), workspace=str(ws.root),
                      jobs=sorted((j.as_dict() for j in jobs.values()), key=lambda j: j["started"], reverse=True)[:10])

    @app.post("/reviews/topic")
    def new_topic(topic: str = Form(...), name: str = Form(""), llm: bool = Form(False), expand: bool = Form(False),
                  semantic: bool = Form(False), max_results: int = Form(100), year_from: str = Form(""),
                  year_to: str = Form("")) -> RedirectResponse:
        topic = topic.strip()
        if len(topic) < 3:
            raise HTTPException(400, "type a topic")
        n = new_name(name, topic)
        opts = {"llm": llm, "expand": expand, "semantic": semantic, "max": max(10, min(max_results, 1000)),
                "year_from": int(year_from) if year_from.strip().isdigit() else None,
                "year_to": int(year_to) if year_to.strip().isdigit() else None}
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
        return render("job.html.j2", job=job.as_dict())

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
        return render("review.html.j2", name=name, s=summary, running=running, has_report=has_report,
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
        return render("screen.html.j2", name=name, rows=rows, stage=stage, show=show, rq=rq, counts=counts,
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
        return render("protocol.html.j2", name=name, version=lv, text=text, error=error)

    @app.post("/r/{name}/protocol")
    def protocol_save(name: str, content: str = Form(...), note: str = Form("")) -> Response:
        s = ws.open(name)
        try:
            proto = Protocol(**json.loads(content))
            P.save_protocol(s, proto, note=note.strip() or "edited in the web interface")
        except Exception as e:
            lv = P.latest_version(s)
            s.close()
            return render("protocol.html.j2", name=name, version=lv, text=content, error=str(e)[:500])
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
        return RedirectResponse(f"/r/{name}/files/report.html", status_code=303)

    @app.get("/r/{name}/files/{fname}")
    def export_file(name: str, fname: str) -> FileResponse:
        ws.db_path(name)  # validates the name
        if fname not in EXPORT_FILES:
            raise HTTPException(404, "not an export file")
        p = ws.export_dir(name) / fname
        if not p.exists():
            raise HTTPException(404, "not exported yet: press 'Build report' first")
        return FileResponse(p)

    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    return app


def serve(workspace: str | Path = ".", host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the web interface only listens on this computer (127.0.0.1)")
    app = create_app(workspace)
    if open_browser:
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
