"""Exports: SLR matrix (CSV), BibTeX, evidence-linked HTML report, synthesis markdown, open-data bundle."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from .. import __version__
from ..agenda import agenda_markdown, current_agenda, gap_matrix
from ..appraisal import critical_questions, final_ratings
from ..claims import traceability
from ..compare import comparison_blocks, conflicts, coverage_map
from ..db import Store, now
from ..gaps import opportunity_map
from ..models import APPRAISAL_ASPECTS, ASPECT_KEYS
from ..protocol import current_protocol
from ..research_gaps import statements
from .prisma import flow_counts, flow_svg, prisma_s_log

METRIC_FIELDS = ("f1", "precision", "recall", "accuracy", "auroc", "auprc", "fpr", "fnr", "asr", "mcc", "specificity",
                 "pairwise_accuracy")


def _included_study_ids(store: Store) -> list[int]:
    ids = flow_counts(store)["included"]["study_ids"]
    if ids:
        return ids
    # exploration mode before screening: every study with full-text evidence
    return [r["study_id"] for r in store.query("SELECT DISTINCT study_id FROM evidence WHERE study_id IS NOT NULL")]


def _primary_report(store: Store, study_id: int) -> dict[str, Any]:
    reps = store.query("SELECT * FROM report WHERE study_id=? ORDER BY (pub_type='preprint'), id", (study_id,))
    return reps[0] if reps else {}


def matrix_rows(store: Store) -> list[dict[str, Any]]:
    rows = []
    for sid in _included_study_ids(store):
        rep = _primary_report(store, sid)
        ev = store.query("SELECT * FROM evidence WHERE study_id=? AND status IN ('auto_verified','human_confirmed') "
                         "ORDER BY id", (sid,))
        metrics = [e for e in ev if e["kind"] == "metric"]
        datasets = sorted({str(d) for e in metrics
                           if (d := (e["conditions"] or {}).get("dataset") or (e["conditions"] or {}).get("column_context"))})
        fr = final_ratings(store, sid)
        row: dict[str, Any] = {
            "study_id": sid, "report_id": rep.get("id"), "title": rep.get("title"), "year": rep.get("year"),
            "venue": rep.get("venue"), "type": rep.get("pub_type"), "doi": rep.get("doi"), "arxiv": rep.get("arxiv_id"),
            "n_reports": store.scalar("SELECT count(*) FROM report WHERE study_id=?", (sid,)),
            "datasets": "; ".join(datasets),
            "results": "; ".join(
                f"{e['field']}={e['value']}{'%' if e['unit'] == 'percent' else ''} [{(e['conditions'] or {}).get('model') or ''}"
                f"|{(e['conditions'] or {}).get('test_independence') or '?'}] (E{e['id']}, p.{e['page']}, {e['status']})"
                for e in metrics[:25]),
        }
        for key, _title, *_ in APPRAISAL_ASPECTS:
            r = fr.get(key)
            row[f"A:{key}"] = (f"{r['rating']} ({r['source']}; " + ",".join(f"E{i}" for i in r["evidence_ids"] or []) + ")"
                               if r else "")
        row["open_questions"] = store.scalar("SELECT count(*) FROM reviewer_question WHERE study_id=? AND answered=0", (sid,))
        rows.append(row)
    return rows


def matrix_csv(store: Store) -> str:
    rows = matrix_rows(store)
    buf = io.StringIO()
    fields = list(rows[0].keys()) if rows else ["study_id"]
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _bib_key(r: dict[str, Any]) -> str:
    a = (r.get("authors") or ["anon"])[0] or "anon"
    last = re.sub(r"[^A-Za-z]", "", a.split(",")[0] if "," in a else a.split()[-1]) or "anon"
    word = next((w for w in re.findall(r"[A-Za-z]+", r.get("title") or "") if len(w) > 3), "paper")
    return f"{last.lower()}{r.get('year') or ''}{word.lower()}{r['id']}"


def bibtex(store: Store) -> str:
    out = []
    for sid in _included_study_ids(store):
        for r in store.query("SELECT * FROM report WHERE study_id=? ORDER BY id", (sid,)):
            etype = {"journal": "article", "conference": "inproceedings"}.get(r.get("pub_type") or "", "misc")
            f = {"title": "{" + (r["title"] or "") + "}", "author": " and ".join(r.get("authors") or []),
                 "year": r.get("year"), "doi": r.get("doi"), "url": r.get("url")}
            if etype == "article":
                f["journal"] = r.get("venue")
            elif etype == "inproceedings":
                f["booktitle"] = r.get("venue")
            if r.get("arxiv_id"):
                f.update(eprint=r["arxiv_id"], archivePrefix="arXiv")
            body = ",\n".join(f"  {k} = {{{v}}}" if not str(v).startswith("{") else f"  {k} = {v}"
                              for k, v in f.items() if v)
            out.append(f"@{etype}{{{_bib_key(r)},\n{body}\n}}")
    return "\n\n".join(out) + "\n"


def synthesis_markdown(store: Store) -> str:
    lines = ["# Evidence-linked synthesis", ""]
    claims = store.query("SELECT * FROM claim ORDER BY section, id")
    by_sec: dict[str, list[dict[str, Any]]] = {}
    for c in claims:
        by_sec.setdefault(c.get("section") or "Findings", []).append(c)
    for sec, cs in by_sec.items():
        lines += [f"## {sec}", ""]
        for c in cs:
            flag = "" if c["approved"] else " _(draft, not approved)_"
            if c["needs_review"]:
                flag += " **[needs review: cited evidence changed]**"
            refs = ", ".join(f"[E{e}](#E{e})" for e in c["evidence_ids"])
            lines.append(f"- {c['text']} ({refs}){flag}")
        lines.append("")
    lines += ["## Evidence entries", ""]
    ids = sorted({e for c in claims for e in c["evidence_ids"]})
    for eid in ids:
        e = store.get("evidence", eid)
        if not e:
            continue
        doc = store.get("document", e["document_id"]) if e.get("document_id") else None
        loc = f"p.{e['page']}" + (f", table {e['table_id']} row {e['row_idx']} col {e['col_idx']}" if e.get("table_id") else "")
        lines.append(f'<a id="E{eid}"></a>**E{eid}** study {e["study_id"]}, {loc}, sha256 {(doc or {}).get("sha256", "")[:12]}, '
                     f"status {e['status']}: \"{(e.get('snippet') or '')[:300]}\"")
    return "\n".join(lines) + "\n"


def ai_use_statement(store: Store) -> str:
    rows = store.query("SELECT stage, tool, model, purpose, human_oversight, count(*) n FROM ai_use "
                       "GROUP BY stage, tool, model, purpose, human_oversight")
    if not rows:
        return ("No generative AI model was used. Machine assistance was limited to rule-based extraction, ranking and "
                "screening suggestions; all inclusion decisions and exported claims were made or confirmed by human reviewers.")
    parts = [f"{r['stage']}: {r['model']} via {r['tool']} for {r['purpose']} ({r['n']} runs); oversight: {r['human_oversight']}"
             for r in rows]
    return ("AI use statement. " + " ".join(parts) + ". Rule-based suggestions (ranking, screening, appraisal) were "
            "reviewed by humans; no exported number relies on unverified model output.")


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{{ title }}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#0f172a;background:#f8fafc;line-height:1.45}
main{max-width:1180px;margin:0 auto;padding:28px}
h1{font-size:28px;margin:0 0 4px}h2{margin-top:36px;border-bottom:2px solid #e2e8f0;padding-bottom:6px}
.muted{color:#64748b}.card{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:14px 18px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:13px;background:#fff}th,td{border:1px solid #e2e8f0;padding:5px 7px;text-align:left;vertical-align:top}
th{background:#f1f5f9}.ok{color:#047857;font-weight:600}.bad{color:#b91c1c;font-weight:600}
.r-met{background:#dcfce7}.r-partly{background:#fef9c3}.r-not_met{background:#fee2e2}.r-not_reported{background:#f1f5f9}.r-not_assessable{background:#e0e7ff}
a.ev{font-size:11px;background:#e0f2fe;border-radius:3px;padding:0 3px;text-decoration:none;color:#075985}
.q{display:grid;grid-template-columns:1fr 1fr;gap:10px}.q div{border-radius:8px;padding:10px;background:#fff;border:1px solid #e2e8f0}
.flag{color:#b45309}code{font-size:12px}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:14px;margin:10px 0}nav.toc a{color:#1d4ed8;text-decoration:none}
.empty{background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:10px 14px;color:#78350f}
details{margin:4px 0}details summary{cursor:pointer}ul.cq{margin:4px 0 8px 18px;padding:0}ul.cq li{margin:2px 0}
td.asp{width:210px}
details.study>summary{list-style:none;display:flex;flex-wrap:wrap;gap:6px 10px;align-items:baseline}details.study>summary::before{content:"▸";color:#64748b}
details.study[open]>summary::before{content:"▾"}details.study[open]>summary{margin-bottom:10px}
.chip{display:inline-block;font-size:11px;background:#f1f5f9;border-radius:10px;padding:1px 8px;color:#334155}.chip-bad{background:#fee2e2;color:#991b1b}
</style></head><body><main>
<h1>{{ title }}</h1>
<p class="muted">Generated {{ generated }} by slr-assistant {{ version }} · mode: {{ mode }} · protocol v{{ protocol_version }}{% if frozen %} (frozen){% endif %}</p>
<nav class="toc"><b>Contents:</b> <a href="#status">Where this review stands</a> <a href="#gate">Gate</a> <a href="#prisma">PRISMA flow</a>
<a href="#studies">Included studies (summary)</a> <a href="#checklist">12-aspect checklist per paper</a> <a href="#comparison">Comparison</a>
<a href="#coverage">Coverage map</a> <a href="#gaps">Gaps and opportunity map</a> <a href="#gap-matrix">Gaps across papers</a> <a href="#agenda">Research agenda (Q1/Q2)</a> <a href="#questions">Reviewer questions</a> <a href="#evidence">Evidence</a></nav>

<h2 id="status">Where this review stands</h2>
<table><tr><th>Records found</th><th>Papers (after duplicates)</th><th>Screened (title/abstract)</th><th>Included</th><th>Included with full text read</th><th>Gap cards</th></tr>
<tr><td>{{ status.records }}</td><td>{{ status.papers }}</td><td>{{ status.screened }} / {{ status.papers }}</td><td>{{ status.included }}</td><td>{{ status.with_text }}</td><td>{{ status.gaps }}</td></tr></table>
{% if status.next %}<div class="empty"><b>Why some sections below are empty, and what fills them:</b><ol>{% for n in status.next %}<li>{{ n }}</li>{% endfor %}</ol></div>{% endif %}

<div class="card"><b>Research questions</b><ol>{% for q in protocol.research_questions %}<li>{{ q }}</li>{% endfor %}</ol>
<b>Inclusion:</b> {{ protocol.inclusion_criteria|join('; ') or '—' }}<br><b>Exclusion:</b> {{ protocol.exclusion_criteria|join('; ') or '—' }}</div>

<h2 id="gate">Submission-ready gate</h2>
<p>{% if gate.submission_ready %}<span class="ok">Submission-ready</span>{% else %}<span class="bad">Not submission-ready</span> (draft export allowed){% endif %}</p>
<table><tr><th>#</th><th>Check</th><th>Status</th><th>Detail</th></tr>
{% for c in gate.checks %}<tr><td>{{ c.n }}</td><td>{{ c.check }}</td><td class="{{ 'ok' if c.passed else 'bad' }}">{{ 'pass' if c.passed else 'missing' }}</td><td>{{ c.detail }}</td></tr>{% endfor %}</table>

<h2 id="prisma">PRISMA 2020 flow</h2>
<div class="card" style="overflow:auto">{{ svg|safe }}</div>
{% if flow.checks %}<p class="flag">Count checks: {{ flow.checks|join('; ') }}</p>{% endif %}

<h2 id="studies">Included studies and 12-aspect appraisal (summary)</h2>
{% if not studies %}<p class="empty">No included studies yet. A paper counts once a reviewer includes it (title/abstract, then full text) or, in exploration mode, once its full text has been read.</p>{% endif %}
<table><tr><th>Study</th>{% for a in aspects %}<th title="{{ a[3] }}">{{ loop.index }}. {{ a[1] }}</th>{% endfor %}</tr>
{% for s in studies %}<tr><td><a href="#S{{ s.study_id }}">S{{ s.study_id }}</a> {{ s.title }} ({{ s.year }})</td>
{% for a in aspects %}{% set r = s.ratings.get(a[0]) %}<td class="r-{{ r.rating if r else '' }}">{{ (r.rating|replace('_',' ')) if r else '' }}{% if r %}<br><span class="muted">{{ r.source }}</span>{% for e in r.evidence_ids or [] %} <a class="ev" href="#E{{ e }}">E{{ e }}</a>{% endfor %}{% endif %}</td>{% endfor %}</tr>{% endfor %}</table>

{% if studies %}<p class="muted" id="checklist-per-paper">One section per paper, closed: click a title to open its results, 12-aspect checklist and questions.</p>{% endif %}
{% for s in studies %}<details class="card study" id="S{{ s.study_id }}"><summary><b>S{{ s.study_id }}. {{ s.title }}</b> <span class="muted">{{ s.venue or '' }} {{ s.year or '' }} · {{ s.type or 'type unknown' }}</span>
<span class="chips"><span class="chip">{{ s.metrics|length }} results</span> <span class="chip {{ 'chip-bad' if s.n_weak else '' }}">{{ s.n_weak }} of 12 aspects not met</span>{% if s.n_open %} <span class="chip">{{ s.n_open }} stated limitations</span>{% endif %}</span></summary>
{% if s.flags %}<p class="flag">Parser flags: {{ s.flags }}</p>{% endif %}
<table><tr><th>Metric</th><th>Value</th><th>System</th><th>Dataset / column</th><th>Test</th><th>Task</th><th>Unit</th><th>Locator</th><th>Status</th></tr>
{% for e in s.metrics %}<tr><td>{{ e.field }}</td><td>{{ e.value }}{{ '%' if e.unit=='percent' else '' }}{% if e.conditions.uncertainty %} ± {{ e.conditions.uncertainty }}{% endif %}</td><td>{{ e.conditions.model or '' }}</td><td>{{ e.conditions.dataset or e.conditions.column_context or '' }}</td><td>{{ e.conditions.test_independence or '?' }}</td><td>{{ e.conditions.task or '?' }}</td><td>{{ e.conditions.eval_unit or '?' }}</td><td><a class="ev" href="#E{{ e.id }}">E{{ e.id }}</a> p.{{ e.page }}</td><td>{{ e.status }}</td></tr>{% endfor %}</table>
<p id="checklist-S{{ s.study_id }}"><b>12-aspect peer-review checklist</b> <span class="muted">(rating · source · evidence; then what to check yourself)</span></p>
<table>{% for c in s.critical %}<tr><td class="asp"><b>{{ loop.index }}. {{ c.title }}</b><br><span class="muted">{{ c.guide }}</span></td>
<td class="r-{{ c.rating or '' }}" style="width:150px">{{ (c.rating or 'not rated')|replace('_',' ') }}<br><span class="muted">{{ c.source or '' }}</span>{% for e in c.evidence_ids %} <a class="ev" href="#E{{ e }}">E{{ e }}</a>{% endfor %}</td>
<td>{% if c.rationale %}<span class="muted">Found: {{ c.rationale }}</span>{% endif %}
{% if c.paper_questions %}<ul class="cq">{% for q in c.paper_questions %}<li><b>This paper:</b> {{ q.question }}</li>{% endfor %}</ul>{% endif %}
<details><summary>Questions to investigate independently ({{ c.questions|length }})</summary><ul class="cq">{% for q in c.questions %}<li>{{ q }}</li>{% endfor %}</ul></details></td></tr>{% endfor %}</table>
{% if s.open %}<p><b>What this paper leaves open</b></p><ul class="cq">{% for e in s.open %}<li>{{ e.field|replace('prior_limitation','earlier methods')|replace('_',' ') }} <a class="ev" href="#E{{ e.id }}">E{{ e.id }}</a>: “{{ e.snippet[:300] }}”</li>{% endfor %}</ul>{% endif %}
</details>{% endfor %}

<h2 id="checklist">12-aspect peer-review checklist: questions for a human reviewer</h2>
<p class="muted">The machine ratings above only show what the text states. These questions need a reviewer's own check (other sources, the code, the data), for every included paper.</p>
<table><tr><th>Aspect</th><th>What to establish</th><th>Critical questions</th></tr>
{% for c in checklist %}<tr><td class="asp"><b>{{ loop.index }}. {{ c.title }}</b></td><td>{{ c.guide }}</td><td><ul class="cq">{% for q in c.questions %}<li>{{ q }}</li>{% endfor %}</ul></td></tr>{% endfor %}</table>

<h2 id="comparison">Comparison of results</h2>
{% if not blocks %}<p class="empty">Nothing to compare yet: comparison needs metric values (F1, accuracy, …) read from the full texts of included studies. Add PDFs, or fetch the open-access ones.</p>{% endif %}
<p class="muted">Results are only compared inside blocks with the same task, metric, evaluation unit, test independence and dataset.</p>
<table><tr><th>Task</th><th>Metric</th><th>Unit</th><th>Test</th><th>Dataset</th><th>Studies</th><th>Pair verdicts</th></tr>
{% for b in blocks %}<tr><td>{{ b.key.task }}</td><td>{{ b.key.metric }}</td><td>{{ b.key.eval_unit }}</td><td>{{ b.key.test_independence }}</td><td>{{ b.key.dataset }}</td><td>{{ b.studies|join(', ') }}</td>
<td>{% for p in b.pairs[:4] %}<a class="ev" href="#E{{ p.a }}">E{{ p.a }}</a>↔<a class="ev" href="#E{{ p.b }}">E{{ p.b }}</a> {{ p.verdict }}: {{ p.reasons|join('; ') }}<br>{% endfor %}{% if b.pairs|length > 4 %}… {{ b.pairs|length - 4 }} more{% endif %}{% if not b.pairs %}single study{% endif %}</td></tr>{% endfor %}</table>

{% if conflicts %}<h2>Conflicting findings</h2>{% for c in conflicts %}<div class="card">{{ c.metric }} on {{ c.dataset }} ({{ c.task }}): {{ c.values }}{% for e in c.evidence_ids %} <a class="ev" href="#E{{ e }}">E{{ e }}</a>{% endfor %}<br>Possible explanations: {{ c.explanations|join('; ') }}</div>{% endfor %}{% endif %}

<h2 id="coverage">Coverage map</h2>
<table><tr><th>Dataset</th><th>Evaluation unit</th><th>Condition</th><th>Task</th><th>Studies</th></tr>
{% for c in coverage.cells %}<tr><td>{{ c.dataset }}</td><td>{{ c.eval_unit }}</td><td>{{ c.condition }}</td><td>{{ c.task }}</td><td>{{ c.studies|join(', ') }}</td></tr>{% endfor %}</table>
{% if coverage.uncovered %}<p class="muted">Uncovered unit × condition cells: {% for u in coverage.uncovered %}{{ u.eval_unit }} × {{ u.condition }}{{ ', ' if not loop.last }}{% endfor %}</p>{% endif %}

<h2 id="gaps">Research gaps and opportunity map</h2>
{% if not gaps %}<p class="empty">No gap cards yet. Gap cards are research gaps checked against the read papers; <code>slr gap suggest</code> (or <b>Find research gaps</b> in <code>slr web</code>) drafts them from what each full text says it leaves open, compared across papers, and from method weaknesses most papers share, and <code>slr gap create</code> adds your own. The opportunity map then places each one as pursue now, quick win, partner or fund, or skip.</p>{% endif %}
<div class="q">{% for qn, label in quadrants %}<div><b>{{ label }}</b><ul>{% for o in opp if o.quadrant == qn %}<li><a href="#G{{ o.gap_id }}">G{{ o.gap_id }}</a> {{ o.title or o.claim }} <span class="muted">(strength {{ o.strength }}, feasibility {{ o.feasibility }}, impact {{ o.impact }}{% if o.needs_review %}, <span class="flag">needs review</span>{% endif %})</span></li>{% endfor %}</ul></div>{% endfor %}</div>
{% for g in gaps %}{% set d = g.detail or {} %}<div class="card" id="G{{ g.id }}"><b>G{{ g.id }}{% if g.title %}. {{ g.title }}{% endif %} · RQ{{ g.rq_index + 1 }} · {{ g.status|replace('_',' ') }}</b>{% if d.kind == 'cross_paper' %} · shared by {{ d.study_ids|length }} papers{% endif %}{% if g.needs_review %} <span class="flag">needs review</span>{% endif %}<br>
{% if d.gap %}<b>Gap:</b> {{ d.gap }}<br>{% endif %}{% if d.why %}<b>Why:</b> {{ d.why }}<br>{% endif %}
{% if d.evidence_ids %}<b>Quotes:</b> {% for eid in d.evidence_ids %}<a class="ev" href="#E{{ eid }}">E{{ eid }}</a> {% endfor %}<br>{% endif %}
{% if d.research_question %}<b>Research question:</b> {{ d.research_question }}<br>{% endif %}{% if d.solution_direction %}<b>Solution direction:</b> {{ d.solution_direction }}<br>{% endif %}
<b>Claim:</b> {{ g.claim.outcome }} of {{ g.claim.comparator }} on {{ g.claim.population }} under {{ g.claim.condition }}<br>
<b>Nearest studies:</b> {% for n in g.nearest_study_ids or [] %}<a href="#S{{ n.study_id }}">S{{ n.study_id }}</a> {{ n.title[:70] }}; {% endfor %}<br>
<b>Counter-evidence:</b> {% for c in g.counter_evidence or [] %}<a class="ev" href="#E{{ c.evidence_id }}">E{{ c.evidence_id }}</a> {{ c.match }} ({{ c.value }}, p.{{ c.page }}); {% else %}none found{% endfor %}<br>
<b>Search coverage:</b> {{ (g.search_coverage or {}).get('sources', [])|join(', ') }}; last search {{ (g.search_coverage or {}).get('last_search') }}; full text missing for {{ ((g.search_coverage or {}).get('full_text_missing') or [])|length }} included report(s)<br>
<b>Minimum experiment:</b> {{ g.min_experiment }}<br><b>Closure condition:</b> {{ g.closure_condition }}</div>{% endfor %}

<h2 id="gap-matrix">Gaps compared across papers</h2>
{% if matrix.gaps %}<p class="muted">R = the paper states it as its own limitation or open problem · A = reports results that may already answer it (check) · N = one of the closest papers.</p>
<div style="overflow:auto"><table><tr><th>Gap</th><th>Raised by</th><th>May answer</th>{% for c in matrix.studies %}<th title="{{ c.title }}"><a href="#S{{ c.study_id }}">S{{ c.study_id }}</a></th>{% endfor %}</tr>
{% for g in matrix.gaps %}<tr><td><a href="#G{{ g.id }}">G{{ g.id }}</a> {{ g.title }}</td><td>{{ g.raised }}</td><td>{{ g.answered }}</td>{% for c in matrix.studies %}{% set v = g.cells.get(c.study_id) or g.cells.get(c.study_id|string) %}<td class="{{ 'r-not_met' if v == 'R' else ('r-met' if v == 'A' else ('r-not_reported' if v == 'N' else '')) }}">{{ v or '' }}</td>{% endfor %}</tr>{% endfor %}</table></div>
{% else %}<p class="empty">No gap cards yet.</p>{% endif %}

<h2 id="agenda">Research agenda for a Q1/Q2 journal paper</h2>
{% if agenda and agenda['items'] %}<p class="muted">Built {{ agenda.generated }} from {{ agenda.papers_read }} papers read in full (of {{ agenda.papers_total }}){% if agenda.model %} with {{ agenda.model }}{% endif %}. Ranked by gap strength, how many papers raise it, impact and feasibility{% if not agenda.feasibility_known %} (unknown: add project_resources to the protocol){% endif %}. Drafts: check the quotes; check each journal's current quartile on SCImago or JCR.</p>
{% for it in agenda['items'] %}<div class="card" data-direction="{{ it.rank }}"><b>{{ it.rank }}. {{ it.title }}</b> <span class="chip">priority {{ it.priority }}</span>{% for k, v in it.parts.items() %} <span class="chip">{{ k }} {{ v }}</span>{% endfor %}<br>
{% if it.working_title %}<b>Working title:</b> {{ it.working_title }}<br>{% endif %}
<b>Gap:</b> {{ it.gap }}<br><b>Raised by:</b> {% for s in it.raised_by[:12] %}<a href="#S{{ s }}">S{{ s }}</a> {% endfor %}{% if it.raised_by|length > 12 %}and {{ it.raised_by|length - 12 }} more {% endif %}{% for e in it.evidence_ids %}<a class="ev" href="#E{{ e }}">E{{ e }}</a> {% endfor %}<br>
{% if it.may_answer %}<b>Check first, may already answer it:</b> {% for s in it.may_answer %}<a href="#S{{ s }}">S{{ s }}</a> {% endfor %}<br>{% endif %}
{% if it.novelty_argument %}<b>Novelty:</b> {{ it.novelty_argument }}<br>{% endif %}{% if it.contribution %}<b>Contribution:</b> {{ it.contribution }}<br>{% endif %}
{% if it.research_questions %}<b>Research questions:</b><ul class="cq">{% for q in it.research_questions %}<li>{{ q }}</li>{% endfor %}</ul>{% endif %}
{% if it.method_outline %}<b>Method:</b> {{ it.method_outline }}<br>{% endif %}{% if it.evaluation_plan %}<b>Evaluation:</b> {{ it.evaluation_plan }}<br>{% endif %}
{% if it.datasets or it.datasets_to_check %}<b>Datasets:</b> {{ it.datasets|join(', ') or '-' }}{% if it.datasets_to_check %} <span class="muted">(named by the model, not found in the read papers: {{ it.datasets_to_check|join(', ') }})</span>{% endif %}<br>{% endif %}
{% if it.risks %}<b>Risks:</b><ul class="cq">{% for r in it.risks %}<li>{{ r }}</li>{% endfor %}</ul>{% endif %}
<b>Candidate journals (check quartile):</b> {% for v in it.venues %}<a href="{{ v.check }}">{{ v.name }}</a> <span class="muted">({{ v.why }})</span>{{ '; ' if not loop.last }}{% endfor %}</div>{% endfor %}
{% if agenda.review_venues %}<p><b>Where to publish the review itself:</b> {% for v in agenda.review_venues %}{{ v.name }}{{ '; ' if not loop.last }}{% endfor %} <span class="muted">(check quartile)</span></p>{% endif %}
{% else %}<p class="empty">No agenda yet: run <code>slr agenda</code> after <code>slr gap suggest</code>, or press <b>Find research gaps</b> in <code>slr web</code>.</p>{% endif %}

<h2 id="questions">Reviewer questions by paper</h2>
{% for s in studies if s.questions %}<p><a href="#S{{ s.study_id }}">S{{ s.study_id }}</a> {{ s.title }}</p><ul class="cq">{% for q in s.questions %}<li>[{{ q.aspect|replace('_',' ') }}] {{ q.question }}</li>{% endfor %}</ul>{% else %}<p class="muted">None yet: they are generated when a paper's full text is appraised.</p>{% endfor %}

<h2 id="evidence">Evidence registry (cited entries)</h2>
<table><tr><th>ID</th><th>Study</th><th>Field</th><th>Value</th><th>Locator</th><th>Snippet</th><th>Status</th></tr>
{% for e in evidence %}<tr id="E{{ e.id }}"><td>E{{ e.id }}</td><td>S{{ e.study_id }}</td><td>{{ e.field }}</td><td>{{ e.value }}</td>
<td>{% if e.path %}<a href="{{ e.path }}#page={{ e.page }}">p.{{ e.page }}</a>{% else %}p.{{ e.page }}{% endif %}{% if e.table_id %}, table {{ e.table_id }} r{{ e.row_idx }} c{{ e.col_idx }} ({{ e.row_header }} / {{ e.col_header }}){% endif %}<br><code>{{ (e.sha256 or '')[:12] }}</code></td>
<td>{{ (e.snippet or '')[:280] }}</td><td>{{ e.status }}</td></tr>{% endfor %}</table>

<h2>Traceability</h2><p>{{ trace.traceable }}/{{ trace.approved_claims }} approved claims trace to a source and locator.</p>
<h2>AI use statement</h2><p>{{ ai_use }}</p>
</main></body></html>"""


def review_status(store: Store, flow: dict[str, Any], n_included: int, n_gaps: int) -> dict[str, Any]:
    """Counts behind the report and, when sections are empty, the next steps that fill them."""
    papers = store.scalar("SELECT count(*) FROM report") or 0
    screened = store.scalar("SELECT count(DISTINCT report_id) FROM screening WHERE is_suggestion=0 AND "
                            "stage='title_abstract'") or 0
    with_text = store.scalar("SELECT count(DISTINCT r.study_id) FROM document d JOIN report r ON r.id=d.report_id") or 0
    nxt = []
    if papers and screened < papers:
        nxt.append(f"Screen titles and abstracts: {screened} of {papers} papers have a reviewer decision "
                   "(slr web → Screen, or slr screen decide). Machine suggestions do not count as decisions.")
    if not flow["included"]["studies"] and not with_text:
        nxt.append("Include papers at full text and add their PDFs (slr web → Fetch open-access PDFs, or upload your own; "
                   "slr fetch-pdfs / slr add-pdf). The per-paper 12-aspect checklist, the comparison of results and "
                   "the coverage map are built from full texts.")
    elif with_text < n_included:
        nxt.append(f"{n_included - with_text} included studies have no full text yet: their checklists stay 'not assessable'.")
    if not n_gaps:
        nxt.append("Draft gap cards once some full texts are read (slr gap suggest, or Find research gaps in slr web); "
                   "they feed the opportunity map.")
    return {"records": store.scalar("SELECT count(*) FROM record") or 0, "papers": papers, "screened": screened,
            "included": flow["included"]["studies"], "with_text": with_text, "gaps": n_gaps, "next": nxt}


def html_report(store: Store, gate_result: dict[str, Any] | None = None) -> str:
    from ..gate import run_gate

    proto = current_protocol(store)
    pv = store.one("SELECT * FROM protocol_version ORDER BY version DESC LIMIT 1") or {}
    flow = flow_counts(store)
    sids = _included_study_ids(store)
    studies = []
    cited: set[int] = set()
    open_all = statements(store)
    for sid in sids:
        rep = _primary_report(store, sid)
        fr = final_ratings(store, sid)
        for r in fr.values():
            cited.update(r.get("evidence_ids") or [])
        metrics = store.query("SELECT * FROM evidence WHERE study_id=? AND kind='metric' AND status IN "
                              "('auto_verified','human_confirmed') ORDER BY page, id", (sid,))
        cited.update(m["id"] for m in metrics)
        doc = store.one("SELECT d.parse_report FROM document d JOIN report r ON r.id=d.report_id WHERE r.study_id=? "
                        "ORDER BY d.id DESC LIMIT 1", (sid,))
        flags = ""
        if doc and doc["parse_report"]:
            pr = doc["parse_report"]
            bits = []
            if pr.get("hidden_spans"):
                bits.append(f"{pr['hidden_spans']} hidden text spans ignored")
            if pr.get("instruction_like"):
                bits.append(f"{len(pr['instruction_like'])} instruction-like passages treated as data")
            if pr.get("needs_ocr_pages"):
                bits.append(f"pages needing OCR: {pr['needs_ocr_pages']}")
            flags = "; ".join(bits)
        studies.append({"study_id": sid, "title": rep.get("title"), "year": rep.get("year"), "venue": rep.get("venue"),
                        "type": rep.get("pub_type"), "n_reports": store.scalar("SELECT count(*) FROM report WHERE study_id=?", (sid,)),
                        "ratings": fr, "metrics": metrics, "flags": flags,
                        "questions": store.query("SELECT * FROM reviewer_question WHERE study_id=?", (sid,)),
                        "critical": critical_questions(store, sid)})
        studies[-1]["n_weak"] = sum(1 for r in fr.values() if (r or {}).get("rating") == "not_met")
        studies[-1]["open"] = open_all.get(sid, [])[:10]
        studies[-1]["n_open"] = len(open_all.get(sid, []))
        cited.update(e["id"] for e in studies[-1]["open"])
    gaps = store.query("SELECT * FROM gap_card ORDER BY id")
    for g in gaps:
        cited.update(c["evidence_id"] for c in g.get("counter_evidence") or [])
        cited.update((g.get("detail") or {}).get("evidence_ids") or [])
    for c in store.query("SELECT evidence_ids FROM claim"):
        cited.update(c["evidence_ids"])
    blocks = comparison_blocks(store, sids)
    confl = conflicts(store)
    evidence = []
    for eid in sorted(cited):
        e = store.get("evidence", eid)
        if not e:
            continue
        d = store.get("document", e["document_id"]) if e.get("document_id") else None
        e["path"] = Path(d["path"]).resolve().as_uri() if d and Path(d["path"]).exists() else None
        evidence.append(e)
    env = Environment(autoescape=select_autoescape(default=True))
    return env.from_string(TEMPLATE).render(
        title=f"{(store.project() or {}).get('name', 'Review')}: {proto.title}", generated=now(), version=__version__,
        mode=(store.project() or {}).get("mode"), protocol=proto, protocol_version=pv.get("version"), frozen=pv.get("frozen"),
        gate=gate_result or run_gate(store), flow=flow, svg=flow_svg(flow), aspects=APPRAISAL_ASPECTS, studies=studies,
        blocks=blocks, conflicts=confl, coverage=coverage_map(store, sids), gaps=gaps, opp=opportunity_map(store),
        quadrants=[("pursue_now", "Pursue now"), ("quick_win", "Quick win"), ("partner_or_fund", "Partner or fund"),
                   ("skip", "Skip")],
        evidence=evidence, trace=traceability(store), ai_use=ai_use_statement(store),
        agenda=current_agenda(store), matrix=gap_matrix(store),
        checklist=critical_questions(store), status=review_status(store, flow, len(sids), len(gaps)))


def export_all(store: Store, out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from ..gate import run_gate

    gate = run_gate(store)
    files = {
        "report.html": html_report(store, gate),
        "slr_matrix.csv": matrix_csv(store),
        "included.bib": bibtex(store),
        "synthesis.md": synthesis_markdown(store),
        "search_log.md": prisma_s_log(store),
        "prisma_flow.svg": flow_svg(flow_counts(store)),
        "prisma_counts.json": json.dumps(flow_counts(store), indent=2),
        "gate.json": json.dumps(gate, indent=2),
        "ai_use_statement.txt": ai_use_statement(store) + "\n",
        "research_agenda.md": agenda_markdown(current_agenda(store)),
    }
    paths = {}
    for name, content in files.items():
        p = out / name
        p.write_text(content, encoding="utf-8")
        paths[name] = str(p)
    store.audit("export.all", None, None, out_dir=str(out))
    return paths


def export_bundle(store: Store, out_zip: str | Path, doi: str | None = None) -> str:
    """Open-data package: search strings, decisions, extraction sheet, appraisal, evidence, audit log."""
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tables = ["protocol_version", "deviation", "search_run", "record", "report", "study", "merge_candidate", "screening",
              "evidence", "appraisal", "reviewer_question", "gap_card", "claim", "ai_use", "audit_log"]
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for t in tables:
            rows = store.query(f"SELECT * FROM {t}")
            if t == "record":
                for r in rows:
                    r.pop("raw", None)
            z.writestr(f"data/{t}.json", json.dumps(rows, indent=1, ensure_ascii=False, default=str))
        z.writestr("slr_matrix.csv", matrix_csv(store))
        z.writestr("search_log.md", prisma_s_log(store))
        z.writestr("prisma_counts.json", json.dumps(flow_counts(store), indent=2))
        z.writestr("README.md", "# Open data package\n\nGenerated by slr-assistant " + __version__ + " at " + now() +
                   ".\n\nContains the protocol versions and deviations, every search exactly as sent, all records, "
                   "screening decisions with reasons, the evidence registry with locators, appraisal ratings, gap cards "
                   "and the audit log. Full-text PDFs are not included for copyright reasons; each evidence entry "
                   "carries the SHA-256 of the PDF it was taken from.\n")
    from ..gate import meta_get, meta_set

    pkg = meta_get(store, "data_package") or {}
    pkg.update({"path": str(out_zip), "created_at": now()})
    if doi:
        pkg["doi"] = doi
    meta_set(store, "data_package", pkg)
    store.audit("export.bundle", None, None, path=str(out_zip), doi=doi)
    return str(out_zip)


__all__ = ["matrix_csv", "bibtex", "html_report", "export_all", "export_bundle", "synthesis_markdown", "ASPECT_KEYS"]
