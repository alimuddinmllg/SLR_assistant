"""A starting draft of a research paper for one research-agenda direction (``slr direction-paper``).

The parts that describe the literature (introduction, related work, the gap) are written by the local model from
verified quotes of the downloaded papers, and every sentence is checked like the SLR draft (paper.Checker): a sentence
without valid evidence ids is removed, one whose numbers or wording are not in its quotes is marked [CHECK]. The plan
taken from the research agenda (questions, contribution, method, evaluation) is shown as a plan for the authors to
confirm, never as a claim about the literature. Experiments, results and conclusion are left to the authors.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .db import Store
from .paper import (
    Checker,
    _authors,
    _cited_studies,
    _fact,
    _study_reports,
    bib,
    docx,
    evidence_pool,
    evidence_sheet,
    latex,
    markdown,
    pick,
    save_structure,
    write_section,
)

Log = Callable[[str], None]
OPEN_FIELDS = ("limitation", "future_work", "prior_limitation")


def files_for(n: int) -> list[str]:
    stem = f"direction{n}_draft"
    return [f"{stem}.docx", f"{stem}.md", f"{stem}.tex", f"{stem}.bib", f"direction{n}_evidence_sheet.csv"]


def _plan(label: str, text: str) -> list[dict[str, Any]]:
    """Text from the research agenda: a plan, not a statement about the literature."""
    return [{"text": f"[PLAN, from the research agenda, confirm or rewrite: {label}] {text.strip()}", "ids": [],
             "status": "authors", "reason": ""}]


def build_direction_paper(store: Store, n: int, backend: Any = None, log: Log = lambda s: None) -> dict[str, Any]:
    from .agenda import current_agenda

    agenda = current_agenda(store) or {}
    items = agenda.get("items") or []
    if not 1 <= n <= len(items):
        raise ValueError(f"the research agenda has {len(items)} directions; pick 1 to {len(items)}"
                         if items else "no research agenda yet: find the research gaps first")
    it = items[n - 1]
    studies = _study_reports(store)
    pool = evidence_pool(store, studies)
    byid = {e["id"]: e for e in pool}
    checker = Checker(store)
    title = it.get("working_title") or it.get("title") or f"Research direction {n}"
    topic = f"{it.get('title') or ''} {it.get('gap') or ''} {' '.join(it.get('research_questions') or [])}"
    raised = set(it.get("raised_by") or [])
    log(f"direction {n}: {title}")
    log(f"{len(studies)} studies, {len(pool)} verified quotes; {len(raised)} papers raise this gap")

    def gather(query: str, k: int, fields: tuple[str, ...] | None, first: list[int] | None = None) -> list[dict[str, Any]]:
        got = [byid[i] for i in first or [] if i in byid]
        # papers that raise the gap first, then the rest of the corpus
        near = [e for e in pick(pool, query, k * 3, 2, fields) if e["id"] not in {x["id"] for x in got}
                and (fields or e["field"] not in OPEN_FIELDS)]  # no field list: what the papers did, not their limits
        near.sort(key=lambda e: e["study_id"] not in raised)
        return (got + near)[:k]

    focus = (f" The paper's problem, precisely: \"{it.get('gap') or it.get('title')}\". Use only evidence about this "
             "exact problem and skip evidence that merely shares words with it (for example another meaning of the "
             "same term, such as private data leaking to an attacker versus test data leaking into training). Fewer, "
             "accurate sentences are better than padding.")
    sec: list[dict[str, Any]] = []

    def add(t: str, paras: list[list[dict[str, Any]]], level: int = 1) -> None:
        sec.append({"title": t, "level": level, "paragraphs": paras})

    log("writing the introduction")
    intro = write_section(backend, checker, (
        f"Write the Introduction of a research paper titled \"{title}\". It motivates this problem: "
        f"\"{it.get('gap') or it.get('title')}\". Explain why the problem matters, what current work does, and where it "
        "falls short, ending on the open problem. Two or three paragraphs, 8 to 12 sentences. Do not describe the new "
        "method; it is not in the evidence." + focus), gather(topic, 36, None, it.get("evidence_ids")), studies, log)
    intro.append(_plan("research questions", " ".join(
        f"RQ{i + 1}: {q}" for i, q in enumerate(it.get("research_questions") or [])) or "none drafted yet"))
    if it.get("contribution"):
        intro.append(_plan("contributions", it["contribution"]))
    add("1. Introduction", intro)

    add("2. Related work", [], 1)
    log("writing related work: approaches")
    a = write_section(backend, checker, (
        f"Write the related work on existing approaches to \"{it.get('title')}\". Group the papers by approach, "
        "say what each group does and what it reports, and compare them. Report numbers only as the evidence gives "
        "them. Three paragraphs, 10 to 15 sentences." + focus), gather(topic, 45, None), studies, log)
    add("2.1 Existing approaches", a or [_authors("no verified evidence matched: add related work by hand")], 2)
    log("writing related work: evaluation and its limits")
    b = write_section(backend, checker, (
        f"Write the related work on how earlier studies evaluate approaches to \"{it.get('title')}\" and the "
        "limitations their authors state. Group common limitations and say which papers state them. Two "
        "paragraphs, 7 to 10 sentences." + focus), gather(topic + " evaluation limitation", 36, OPEN_FIELDS),
        studies, log)
    add("2.2 Evaluation practice and stated limitations", b or [_authors("no stated limitations matched")], 2)

    log("writing the research gap")
    g = write_section(backend, checker, (
        f"Write the paragraph that states the research gap: \"{it.get('gap')}\". Use the limitations and future work "
        "that the papers state, say how many and which kinds of studies leave it open, and why it is still open. "
        "One or two paragraphs, 5 to 8 sentences." + focus), gather(it.get("gap") or topic, 24, OPEN_FIELDS,
                                                            it.get("evidence_ids")), studies, log)
    gap_paras = g or [_authors("no verified evidence for the gap")]
    if it.get("novelty_argument"):
        gap_paras.append(_plan("novelty", it["novelty_argument"]))
    if it.get("may_answer"):
        mays = ", ".join(_ref(studies, s) for s in it["may_answer"] if s in studies)
        if mays:
            gap_paras.append(_authors(f"read these first, they may already answer the gap: {mays}"))
    add("3. Research gap and contributions", gap_paras)

    method = [_plan("method", it["method_outline"])] if it.get("method_outline") else []
    log("writing the building blocks from prior work")
    m = write_section(backend, checker, (
        f"Write one paragraph (4 to 6 sentences) on techniques from earlier work that a new method for "
        f"\"{it.get('title')}\" could build on or must be compared with. Only describe what the papers did." + focus),
        gather((it.get("method_outline") or "") + " " + topic, 20, None), studies, log)
    add("4. Proposed method", (m[:1] if m else []) + method +
        [_authors("describe your method, its design choices and why they address the gap")])

    ds = it.get("datasets") or []
    setup = [_fact("Datasets used by the reviewed papers that fit this direction: " + ", ".join(ds) + ".")] if ds else []
    if it.get("datasets_to_check"):
        setup.append(_authors("the model also named these datasets, which none of the read papers use; check they "
                              "exist before relying on them: " + ", ".join(it["datasets_to_check"])))
    if it.get("evaluation_plan"):
        setup.append(_plan("evaluation", it["evaluation_plan"]))
    setup.append(_authors("datasets and splits, baselines, metrics, implementation details and hardware"))
    add("5. Experimental setup", setup)
    add("6. Results", [_authors("your experiments: tables and figures, with the numbers from your runs")])
    risks = [_plan("risks", "; ".join(it["risks"]))] if it.get("risks") else []
    add("7. Discussion", [_authors("what the results mean, threats to validity")] + risks)
    add("8. Conclusion", [_authors("write after the results")])

    abstract = ("[AUTHORS: write the abstract after the experiments.] Draft motivation, from the research gap: "
                + re.sub(r"\s+", " ", it.get("gap") or "").strip())
    venues = "; ".join(v["name"] for v in it.get("venues") or [])
    return {"title": title, "sections": sec, "studies": studies, "pool": byid, "abstract": abstract,
            "model": getattr(backend, "name", None), "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bibname": f"direction{n}_draft", "sheet": f"direction{n}_evidence_sheet.csv",
            "note": "[PLAN] text comes from the research agenda and is yours to confirm; sections 5 to 8 are for "
                    "your own experiments." + (f" Candidate journals: {venues} (check the quartile)." if venues else "")}


def _ref(studies: dict[int, dict[str, Any]], sid: int) -> str:
    from .paper import _label

    who, year = _label(studies[sid])
    return f"{who} ({year})"


def write_direction_paper(store: Store, out_dir: str | Path, n: int, backend: Any = None,
                          log: Log = lambda s: None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paper = build_direction_paper(store, n, backend, log)
    names = files_for(n)
    stem = f"direction{n}_draft"
    (out / f"{stem}.md").write_text(markdown(paper), encoding="utf-8")
    (out / f"{stem}.tex").write_text(latex(paper), encoding="utf-8")
    (out / f"{stem}.bib").write_text(bib(paper), encoding="utf-8")
    (out / f"{stem}.docx").write_bytes(docx(paper))
    (out / f"direction{n}_evidence_sheet.csv").write_text(evidence_sheet(paper), encoding="utf-8")
    save_structure(paper, out / f"{stem}.json")
    st = Counter(x["status"] for s in paper["sections"] for p in s["paragraphs"] for x in p)
    res = {"direction": n, "title": paper["title"], "sentences_kept": st["ok"], "sentences_to_check": st["check"],
           "sentences_removed": st["removed"], "cited_studies": len(_cited_studies(paper)), "model": paper["model"],
           "files": {f: str(out / f) for f in names}}
    store.audit("paper.direction_draft", "review", None, direction=n, model=paper["model"], kept=st["ok"],
                check=st["check"], removed=st["removed"])
    if paper["model"]:
        store.insert("ai_use", stage=f"research paper draft (direction {n})", tool="slr-assistant",
                     model=paper["model"],
                     purpose="drafted the literature parts of a research paper from verified quotes; each sentence "
                             "re-checked against its quotes",
                     human_oversight="authors review every sentence with the evidence sheet and write the method, "
                                     "experiments and results")
    return res
