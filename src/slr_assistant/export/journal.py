"""Journal-ready supplements: PRISMA 2020 checklist, study characteristics table (LaTeX, Markdown, Word),
risk-of-bias traffic-light figure, per-database search appendix and a data availability statement.

Everything here is generated from the review database. Items the tool cannot know (rationale,
discussion, funding) are listed as "author to complete" instead of being filled with guesses.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from html import escape
from pathlib import Path
from typing import Any

from .. import __version__
from ..appraisal import final_ratings
from ..db import Store
from ..models import APPRAISAL_ASPECTS
from ..protocol import current_protocol
from .prisma import flow_counts
from .report import _included_study_ids, _primary_report

RATING_SYMBOL = {"met": ("+", "#1a9850", "low concern"), "partly": ("~", "#fdae61", "some concern"),
                 "not_met": ("−", "#d73027", "high concern"), "not_reported": ("?", "#bdbdbd", "not reported")}


# ------------------------------------------------------------------------------ characteristics table


def _first_author(rep: dict[str, Any]) -> str:
    authors = rep.get("authors") or []
    if isinstance(authors, str):
        authors = [authors]
    if not authors:
        return ""
    a = str(authors[0]).strip()
    surname = a.split(",")[0] if "," in a else a.split()[-1] if a.split() else a
    return surname + (" et al." if len(authors) > 1 else "")


def _study_label(rep: dict[str, Any], sid: int) -> str:
    """'Surname et al. (2024)'; without authors, the first words of the title."""
    who = _first_author(rep)
    if not who:
        words = (rep.get("title") or "").split()
        who = " ".join(words[:4]) + ("…" if len(words) > 4 else "") if words else f"Study {sid}"
    return f"{who} ({rep.get('year') or 'n.d.'})"


def characteristics_rows(store: Store) -> list[dict[str, Any]]:
    """One row per included study: identity, design facts from verified evidence, appraisal tally."""
    rows = []
    for sid in _included_study_ids(store):
        rep = _primary_report(store, sid)
        ev = store.query("SELECT field, value, unit, conditions FROM evidence WHERE study_id=? AND "
                         "status IN ('auto_verified','human_confirmed') ORDER BY id", (sid,))
        datasets = sorted({str(d) for e in ev if (d := (e["conditions"] or {}).get("dataset"))})
        metrics = sorted({e["field"] for e in ev if e["field"] in _METRICS})
        fr = final_ratings(store, sid)
        tally = {k: sum(1 for r in fr.values() if r["rating"] == k) for k in RATING_SYMBOL}
        rows.append({
            "study": _study_label(rep, sid),
            "title": rep.get("title") or "",
            "year": rep.get("year") or "",
            "venue": rep.get("venue") or "",
            "type": rep.get("pub_type") or "",
            "doi": rep.get("doi") or (f"arXiv:{rep['arxiv_id']}" if rep.get("arxiv_id") else ""),
            "datasets": "; ".join(datasets),
            "metrics": ", ".join(metrics),
            "appraisal": (f"{tally['met']} low / {tally['partly']} some / {tally['not_met']} high / "
                          f"{tally['not_reported']} n.r." if fr else "not appraised"),
            "study_id": sid,
        })
    return rows


_METRICS = {"f1", "precision", "recall", "accuracy", "auroc", "auprc", "fpr", "fnr", "asr", "mcc", "specificity",
            "pairwise_accuracy"}
_COLUMNS = [("study", "Study"), ("venue", "Venue"), ("type", "Type"), ("datasets", "Datasets"),
            ("metrics", "Metrics"), ("appraisal", "Appraisal (12 aspects)")]


_TEX_ESCAPES = str.maketrans({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                              "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"})


def _tex(s: Any) -> str:
    return str(s).translate(_TEX_ESCAPES)


def characteristics_latex(rows: list[dict[str, Any]]) -> str:
    """booktabs + longtable, ready to \\input{} into a manuscript."""
    head = " & ".join(rf"\textbf{{{t}}}" for _, t in _COLUMNS) + r" \\"
    lines = [
        "% Requires \\usepackage{booktabs,longtable,array}",
        r"\begin{longtable}{p{2.6cm}p{3.2cm}p{1.4cm}p{3cm}p{2.4cm}p{2.6cm}}",
        r"\caption{Characteristics of included studies}\label{tab:characteristics}\\",
        r"\toprule", head, r"\midrule", r"\endfirsthead",
        r"\toprule", head, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    for r in rows:
        lines.append(" & ".join(_tex(r[k]) for k, _ in _COLUMNS) + r" \\")
    if not rows:
        lines.append(r"\multicolumn{6}{c}{No included studies yet.} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines) + "\n"


def characteristics_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["Table: Characteristics of included studies", "",
             "| " + " | ".join(t for _, t in _COLUMNS) + " |", "|" + "---|" * len(_COLUMNS)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]).replace("|", "\\|") for k, _ in _COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def characteristics_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    fields = ["study_id", "study", "title", "year", "venue", "type", "doi", "datasets", "metrics", "appraisal"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


# ------------------------------------------------------------------------------ minimal .docx writer

_CT = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
       '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
       '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
       '<Default Extension="xml" ContentType="application/xml"/>'
       '<Override PartName="/word/document.xml" '
       'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
         'officeDocument" Target="word/document.xml"/></Relationships>')


def _w_par(text: str, bold: bool = False, size: int = 18) -> str:
    rpr = f"<w:rPr>{'<w:b/>' if bold else ''}<w:sz w:val=\"{size}\"/></w:rPr>"
    return f'<w:p><w:r>{rpr}<w:t xml:space="preserve">{escape(str(text))}</w:t></w:r></w:p>'


def _w_table(header: list[str], body: list[list[str]]) -> str:
    border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
                     for s in ("top", "bottom", "insideH"))
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>{border}</w:tblBorders></w:tblPr>']
    for i, row in enumerate([header] + body):
        cells = "".join(f"<w:tc><w:tcPr/>{_w_par(c, bold=i == 0)}</w:tc>" for c in row)
        out.append(f"<w:tr>{'<w:trPr><w:tblHeader/></w:trPr>' if i == 0 else ''}{cells}</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def docx_bytes(title: str, header: list[str], body: list[list[str]], note: str = "") -> bytes:
    """A Word document holding one captioned table (landscape A4). No python-docx needed."""
    xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
           + _w_par(title, bold=True, size=22) + _w_table(header, body) + (_w_par(note, size=16) if note else "")
           + '<w:sectPr><w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/>'
             '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr></w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CT)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def characteristics_docx(rows: list[dict[str, Any]]) -> bytes:
    return docx_bytes("Table 1. Characteristics of included studies", [t for _, t in _COLUMNS],
                      [[str(r[k]) for k, _ in _COLUMNS] for r in rows],
                      "Appraisal counts the 12 REFORMS-based aspects rated low / some / high concern or not reported.")


# ------------------------------------------------------------------------------ traffic-light figure


def appraisal_matrix(store: Store) -> list[dict[str, Any]]:
    out = []
    for sid in _included_study_ids(store):
        rep = _primary_report(store, sid)
        fr = final_ratings(store, sid)
        out.append({"label": _study_label(rep, sid),
                    "ratings": {k: (fr[k]["rating"], fr[k]["source"]) for k in fr}})
    return out


def traffic_light_svg(store: Store) -> str:
    """Studies x appraisal aspects; colour plus a symbol so it reads in greyscale and for colour-blind readers.
    Auto (unconfirmed) ratings are drawn hollow."""
    rows = appraisal_matrix(store)
    aspects = [(k, t) for k, t, *_ in APPRAISAL_ASPECTS]
    cell, left, top = 26, 190, 150
    w = left + cell * len(aspects) + 150  # room for the last rotated labels
    h = top + cell * max(1, len(rows)) + 70
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'font-family="Helvetica, Arial, sans-serif" font-size="11">', '<rect width="100%" height="100%" fill="#fff"/>']
    for j, (_k, t) in enumerate(aspects):
        x = left + j * cell + cell / 2
        p.append(f'<text transform="translate({x + 4},{top - 8}) rotate(-55)" fill="#222">{escape(t)}</text>')
    for i, r in enumerate(rows):
        y = top + i * cell + cell / 2
        p.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" fill="#222">{escape(r["label"][:30])}</text>')
        for j, (k, _t) in enumerate(aspects):
            x = left + j * cell + cell / 2
            rating, source = r["ratings"].get(k, ("not_reported", "none"))
            sym, col, _ = RATING_SYMBOL.get(rating, RATING_SYMBOL["not_reported"])
            hollow = source == "auto" or source == "none"
            fill, stroke, tcol = ("#fff", col, col) if hollow else (col, col, "#fff")
            p.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
            p.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle" font-weight="bold" fill="{tcol}">{sym}</text>')
    if not rows:
        p.append(f'<text x="{left}" y="{top + 16}" fill="#666">No included studies yet.</text>')
    ly = h - 40
    x = 20
    for _rating, (sym, col, label) in RATING_SYMBOL.items():
        p.append(f'<circle cx="{x + 8}" cy="{ly}" r="8" fill="{col}"/><text x="{x + 8}" y="{ly + 4}" '
                 f'text-anchor="middle" fill="#fff" font-weight="bold">{sym}</text>'
                 f'<text x="{x + 22}" y="{ly + 4}" fill="#222">{label}</text>')
        x += 120
    p.append(f'<text x="20" y="{ly + 24}" fill="#555">Filled: rated by a reviewer. Hollow: machine suggestion, '
             f'not yet confirmed.</text>')
    p.append("</svg>")
    return "\n".join(p) + "\n"


# ------------------------------------------------------------------------------ PRISMA 2020 checklist

# (item, section, topic, where the tool can point, or None when the author must write it)
PRISMA_2020: list[tuple[str, str, str, str | None]] = [
    ("1", "Title", "Title", None),
    ("2", "Abstract", "Abstract", None),
    ("3", "Introduction", "Rationale", None),
    ("4", "Introduction", "Objectives", "protocol: research questions"),
    ("5", "Methods", "Eligibility criteria", "protocol: inclusion and exclusion criteria"),
    ("6", "Methods", "Information sources", "search_appendix.md (sources and dates searched)"),
    ("7", "Methods", "Search strategy", "search_appendix.md (exact strings as sent)"),
    ("8", "Methods", "Selection process", "screening log in the open-data bundle; kappa in gate.json"),
    ("9", "Methods", "Data collection process", "evidence registry (locators, verification status)"),
    ("10a", "Methods", "Data items: outcomes", "slr_matrix.csv (metrics)"),
    ("10b", "Methods", "Data items: other variables", "slr_matrix.csv (datasets, settings)"),
    ("11", "Methods", "Study risk of bias assessment", "12-aspect REFORMS-based appraisal (see figure)"),
    ("12", "Methods", "Effect measures", None),
    ("13a", "Methods", "Synthesis methods: eligibility for each synthesis", "comparability blocks in report.html"),
    ("13b", "Methods", "Synthesis methods: data preparation", None),
    ("13c", "Methods", "Synthesis methods: tabulation and display", "characteristics table; traffic-light figure"),
    ("13d", "Methods", "Synthesis methods: methods used", None),
    ("13e", "Methods", "Synthesis methods: heterogeneity", None),
    ("13f", "Methods", "Synthesis methods: sensitivity analyses", None),
    ("14", "Methods", "Reporting bias assessment", None),
    ("15", "Methods", "Certainty assessment", None),
    ("16a", "Results", "Study selection: flow", "prisma_flow.svg, prisma_counts.json"),
    ("16b", "Results", "Study selection: excluded studies", "full-text exclusion reasons in prisma_counts.json"),
    ("17", "Results", "Study characteristics", "characteristics.tex / .docx / .md"),
    ("18", "Results", "Risk of bias in studies", "appraisal_traffic_light.svg"),
    ("19", "Results", "Results of individual studies", "slr_matrix.csv (each value with page locator)"),
    ("20a", "Results", "Results of syntheses: characteristics and risk of bias", None),
    ("20b", "Results", "Results of syntheses: statistical results", None),
    ("20c", "Results", "Results of syntheses: heterogeneity", None),
    ("20d", "Results", "Results of syntheses: sensitivity", None),
    ("21", "Results", "Reporting biases", None),
    ("22", "Results", "Certainty of evidence", None),
    ("23a", "Discussion", "Interpretation", None),
    ("23b", "Discussion", "Limitations of the evidence", "appraisal concerns; gap cards"),
    ("23c", "Discussion", "Limitations of the review process", "ai_use_statement.txt; protocol deviations"),
    ("23d", "Discussion", "Implications", "gap cards in report.html"),
    ("24a", "Other information", "Registration", "protocol: registration"),
    ("24b", "Other information", "Protocol access", "protocol versions in the open-data bundle"),
    ("24c", "Other information", "Amendments to protocol", "deviations in search_appendix.md"),
    ("25", "Other information", "Support", None),
    ("26", "Other information", "Competing interests", None),
    ("27", "Other information", "Availability of data, code and other materials", "data_availability.txt"),
]


def prisma_checklist(store: Store) -> str:
    """PRISMA 2020 items with what the tool already supplies and what is left for the authors."""
    proto = current_protocol(store)
    counts = flow_counts(store)
    n_runs = store.scalar("SELECT count(*) FROM search_run WHERE status='ok'") or 0
    n_appraised = store.scalar("SELECT count(DISTINCT study_id) FROM appraisal") or 0
    n_dev = store.scalar("SELECT count(*) FROM deviation") or 0
    facts = {
        "4": f"{len(proto.research_questions)} research question(s) in protocol",
        "5": f"{len(proto.inclusion_criteria)} inclusion / {len(proto.exclusion_criteria)} exclusion criteria",
        "6": f"{len(counts['identification']['databases'])} database(s), {n_runs} logged search run(s)",
        "7": f"{n_runs} exact query string(s) logged",
        "11": f"{n_appraised} study(ies) appraised",
        "16a": f"{counts['included']['studies']} study(ies) included from "
               f"{counts['identification']['database_records']} database record(s)",
        "24a": proto.registration or "no registration recorded",
        "24c": f"{n_dev} deviation(s) logged",
    }
    lines = ["# PRISMA 2020 checklist", "",
             "Items marked **supplied** point to material this tool generated; check each before submission. "
             "Items marked **author** are for the manuscript text.", "",
             "| Item | Section | Topic | Status | Where / what the tool found |", "|---|---|---|---|---|"]
    for item, section, topic, where in PRISMA_2020:
        status = "supplied" if where else "author"
        detail = "; ".join(x for x in (where, facts.get(item)) if x) or "to complete in the manuscript"
        lines.append(f"| {item} | {section} | {topic} | **{status}** | {detail} |")
    lines += ["", "Abstract: also report against the PRISMA 2020 for Abstracts checklist.",
              "Search: the PRISMA-S items are covered by `search_appendix.md`."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ search appendix


def search_appendix(store: Store) -> str:
    """Supplementary file S1: one section per database with every exact string, date, limits and hits."""
    proto = current_protocol(store)
    runs = store.query("SELECT * FROM search_run ORDER BY source, id")
    limits = []
    if proto.year_from or proto.year_to:
        limits.append(f"publication years {proto.year_from or '…'}–{proto.year_to or '…'}")
    lines = ["# Supplementary file S1. Search strategies", "",
             f"Review: {proto.title}", "",
             "Concept blocks (OR within a block, AND between blocks):", ""]
    for i, block in enumerate(proto.search_terms, 1):
        lines.append(f"{i}. " + " OR ".join(f'"{t}"' if " " in t else t for t in block))
    lines += ["", f"Limits applied at search time: {', '.join(limits) if limits else 'none'}.", ""]
    by_source: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_source.setdefault(r["source"], []).append(r)
    for src, rs in by_source.items():
        ok = [r for r in rs if r["status"] == "ok"]
        lines += [f"## {src}", "",
                  f"Interface: {rs[0]['kind']} API. Runs: {len(rs)} ({len(ok)} succeeded). "
                  f"Records retrieved: {sum(r['n_results'] or 0 for r in ok)}.", ""]
        for r in rs:
            lines += [f"### Run {r['id']}: {r['executed_at'][:10]}, {r['n_results'] or 0} results, {r['status']}", "",
                      "```", r["query_sent"] or "", "```"]
            params = r.get("params")
            if params:
                lines += ["", "Parameters: `" + json.dumps(params, ensure_ascii=False, sort_keys=True)[:600] + "`"]
            if r.get("error"):
                lines += ["", f"Error: {r['error'][:200]}"]
            lines.append("")
    if not runs:
        lines.append("No searches have been run yet.")
    dev = store.query("SELECT * FROM deviation ORDER BY id")
    if dev:
        lines += ["## Protocol amendments", ""]
        lines += [f"- v{d['protocol_version']} ({d['created_at'][:10]}): {d['description']}. Reason: {d['reason']}"
                  for d in dev]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------------------ data availability


def data_availability(store: Store) -> str:
    from ..gate import meta_get

    pkg = meta_get(store, "data_package") or {}
    where = (f"are openly available at https://doi.org/{pkg['doi']}" if pkg.get("doi") else
             "are provided as supplementary material (open-data package)" if pkg.get("path") else
             "will be deposited in a public repository on acceptance [add DOI]")
    return (
        "Data availability statement\n\n"
        f"The search strategies as executed, all retrieved records, screening decisions with reasons, the extraction "
        f"sheet with page-level locators for every extracted value, risk-of-bias ratings and the full audit log {where}. "
        "Full-text articles are not shared for copyright reasons; each extracted value records the SHA-256 checksum of "
        "the PDF it came from, so others can check it against their own copy. "
        f"The records were managed with slr-assistant {__version__}.\n"
    )


# ------------------------------------------------------------------------------ entry point


def export_journal(store: Store, out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = characteristics_rows(store)
    text_files = {
        "prisma_2020_checklist.md": prisma_checklist(store),
        "characteristics.tex": characteristics_latex(rows),
        "characteristics.md": characteristics_markdown(rows),
        "characteristics.csv": characteristics_csv(rows),
        "appraisal_traffic_light.svg": traffic_light_svg(store),
        "search_appendix.md": search_appendix(store),
        "data_availability.txt": data_availability(store),
    }
    paths: dict[str, str] = {}
    for name, content in text_files.items():
        p = out / name
        p.write_text(content, encoding="utf-8")
        paths[name] = str(p)
    p = out / "characteristics.docx"
    p.write_bytes(characteristics_docx(rows))
    paths["characteristics.docx"] = str(p)
    store.audit("export.journal", None, None, out_dir=str(out))
    return paths


__all__ = ["export_journal", "prisma_checklist", "characteristics_rows", "characteristics_latex", "traffic_light_svg",
           "search_appendix", "data_availability", "docx_bytes"]
