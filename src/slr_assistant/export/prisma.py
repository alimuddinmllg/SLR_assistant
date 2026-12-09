"""PRISMA 2020 flow counts (new reviews, databases + other methods), consistency checks, SVG, PRISMA-S log."""

from __future__ import annotations

from html import escape
from typing import Any

from ..db import Store
from ..screening import final_decision


def flow_counts(store: Store) -> dict[str, Any]:
    runs = store.query("SELECT * FROM search_run WHERE status='ok'")
    db_runs = {r["id"] for r in runs if r["kind"] == "database"}
    other_runs = {r["id"] for r in runs if r["kind"] != "database"}
    per_source: dict[str, int] = {}
    for r in runs:
        if r["kind"] == "database":
            per_source[r["source"]] = per_source.get(r["source"], 0) + (r["n_results"] or 0)
    recs = store.query("SELECT id, search_run_id, report_id FROM record")
    db_records = [r for r in recs if r["search_run_id"] in db_runs]
    other_records = [r for r in recs if r["search_run_id"] in other_runs]

    # reports first reached through databases vs only through other methods (snowballing, imports)
    db_reports = {r["report_id"] for r in db_records if r["report_id"]}
    other_only_reports = {r["report_id"] for r in other_records if r["report_id"]} - db_reports

    ta = {rid: final_decision(store, rid, "title_abstract")[0] for rid in db_reports | other_only_reports}
    ft = {rid: final_decision(store, rid, "full_text") for rid in db_reports | other_only_reports}

    def branch(reports: set[int]) -> dict[str, Any]:
        screened = [r for r in reports if ta[r] in ("include", "exclude", "unclear", "conflict")]
        excluded_ta = [r for r in reports if ta[r] == "exclude"]
        sought = [r for r in reports if ta[r] in ("include", "unclear")]
        not_retrieved = [r for r in sought if not store.scalar("SELECT count(*) FROM document WHERE report_id=?", (r,))]
        assessed = [r for r in sought if r not in not_retrieved]
        excl_ft: dict[str, int] = {}
        for r in assessed:
            d, why = ft[r]
            if d == "exclude":
                excl_ft[why or "no reason recorded"] = excl_ft.get(why or "no reason recorded", 0) + 1
        included = [r for r in assessed if ft[r][0] == "include"]
        awaiting = [r for r in assessed if ft[r][0] in ("pending", "conflict", "unclear")]
        return {"screened": len(screened), "excluded_screening": len(excluded_ta), "sought": len(sought),
                "not_retrieved": len(not_retrieved), "assessed": len(assessed), "excluded_full_text": excl_ft,
                "included_reports": included, "awaiting": len(awaiting),
                "unscreened": len([r for r in reports if ta[r] == "pending"])}

    dbb, oth = branch(db_reports), branch(other_only_reports)
    included_reports = sorted(set(dbb["included_reports"]) | set(oth["included_reports"]))
    studies = sorted({store.scalar("SELECT study_id FROM report WHERE id=?", (r,)) for r in included_reports})
    # all reports of included studies (a study can have several reports)
    reports_of_included = store.scalar(
        f"SELECT count(*) FROM report WHERE study_id IN ({','.join('?' * len(studies))})", studies) if studies else 0
    out: dict[str, Any] = {
        "identification": {"databases": per_source, "database_records": len(db_records),
                           "other_methods_records": len(other_records),
                           "duplicates_removed": len(db_records) - len(db_reports)},
        "databases": {k: v for k, v in dbb.items() if k != "included_reports"},
        "other_methods": {k: v for k, v in oth.items() if k != "included_reports"},
        "included": {"studies": len(studies), "reports": reports_of_included, "study_ids": studies},
    }
    out["checks"] = consistency_checks(out)
    return out


def consistency_checks(c: dict[str, Any]) -> list[str]:
    problems = []
    d = c["databases"]
    if c["identification"]["database_records"] - c["identification"]["duplicates_removed"] != (
            d["screened"] + d["unscreened"]):
        problems.append("records after deduplication != screened + unscreened")
    if d["screened"] - d["excluded_screening"] < d["sought"] - 0:
        problems.append("more reports sought than passed screening")
    for name in ("databases", "other_methods"):
        b = c[name]
        if b["sought"] != b["not_retrieved"] + b["assessed"]:
            problems.append(f"{name}: sought != not retrieved + assessed")
        if b["assessed"] < sum(b["excluded_full_text"].values()):
            problems.append(f"{name}: more full-text exclusions than assessed reports")
        if b["unscreened"]:
            problems.append(f"{name}: {b['unscreened']} reports not yet screened")
        if b["awaiting"]:
            problems.append(f"{name}: {b['awaiting']} assessed reports awaiting a full-text decision or adjudication")
    return problems


def _box(x: int, y: int, w: int, h: int, lines: list[str], fill: str = "#ffffff") -> str:
    t = "".join(f'<tspan x="{x + 10}" dy="{0 if i == 0 else 16}">{escape(s)}</tspan>' for i, s in enumerate(lines))
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="#334155"/>'
            f'<text x="{x + 10}" y="{y + 20}" font-family="Arial" font-size="12" fill="#0f172a">{t}</text>')


def _arrow(x1: int, y1: int, x2: int, y2: int) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#334155" marker-end="url(#a)"/>'


def flow_svg(c: dict[str, Any]) -> str:
    d, o, i = c["databases"], c["other_methods"], c["identification"]
    src = [f"  {k}: {v}" for k, v in sorted(i["databases"].items())]
    ex = [f"  {k[:38]}: {v}" for k, v in sorted(d["excluded_full_text"].items())] or ["  none"]
    exo = [f"  {k[:30]}: {v}" for k, v in sorted(o["excluded_full_text"].items())] or ["  none"]
    h1 = 40 + 16 * len(src)
    parts = [
        _box(20, 20, 330, h1, [f"Records identified from databases (n = {i['database_records']})", *src], "#eef2ff"),
        _box(400, 20, 300, 56, ["Records removed before screening:", f"  duplicates (n = {i['duplicates_removed']})"]),
        _box(740, 20, 300, 56, ["Records identified via other methods", f"  (snowballing, imports) (n = {i['other_methods_records']})"], "#eef2ff"),
        _box(20, 60 + h1, 330, 40, [f"Records screened (n = {d['screened']})"]),
        _box(400, 60 + h1, 300, 40, [f"Records excluded (n = {d['excluded_screening']})"]),
        _box(20, 130 + h1, 330, 40, [f"Reports sought for retrieval (n = {d['sought']})"]),
        _box(400, 130 + h1, 300, 40, [f"Reports not retrieved (n = {d['not_retrieved']})"]),
        _box(740, 130 + h1, 300, 40, [f"Reports sought for retrieval (n = {o['sought']})"]),
        _box(20, 200 + h1, 330, 40, [f"Reports assessed for eligibility (n = {d['assessed']})"]),
        _box(400, 200 + h1, 300, 24 + 16 * len(ex), ["Reports excluded:", *ex]),
        _box(740, 200 + h1, 300, 40, [f"Reports assessed (n = {o['assessed']})"]),
        _box(740, 260 + h1, 300, 24 + 16 * len(exo), ["Reports excluded:", *exo]),
        _box(20, 300 + h1 + 16 * len(ex), 330, 56, [f"Studies included in review (n = {c['included']['studies']})",
                                                    f"Reports of included studies (n = {c['included']['reports']})"], "#ecfdf5"),
        _arrow(185, 20 + h1, 185, 60 + h1), _arrow(185, 100 + h1, 185, 130 + h1), _arrow(185, 170 + h1, 185, 200 + h1),
        _arrow(185, 240 + h1, 185, 300 + h1 + 16 * len(ex)), _arrow(350, 80 + h1, 400, 80 + h1),
        _arrow(350, 150 + h1, 400, 150 + h1), _arrow(350, 220 + h1, 400, 220 + h1), _arrow(350, 40, 400, 40),
        _arrow(890, 76, 890, 130 + h1), _arrow(890, 170 + h1, 890, 200 + h1),
    ]
    height = 380 + h1 + 16 * len(ex)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}" '
            f'role="img" aria-label="PRISMA 2020 flow diagram"><defs><marker id="a" markerWidth="8" markerHeight="8" '
            f'refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#334155"/></marker></defs>'
            f'<rect width="100%" height="100%" fill="#ffffff"/>{"".join(parts)}</svg>')


def prisma_s_log(store: Store) -> str:
    """PRISMA-S style search log: each source, exact query as sent, date, filters, result count, failures."""
    lines = ["# Search log (PRISMA-S)", "", "| # | Source | Kind | Executed (UTC) | Results | Status | Exact query sent |",
             "|---|---|---|---|---|---|---|"]
    for r in store.query("SELECT * FROM search_run ORDER BY id"):
        q = (r["query_sent"] or "").replace("|", "\\|")
        lines.append(f"| {r['id']} | {r['source']} | {r['kind']} | {r['executed_at']} | {r['n_results'] or 0} | "
                     f"{r['status']}{(': ' + r['error'][:80]) if r.get('error') else ''} | `{q}` |")
    lines += ["", "Filters and full request parameters are stored with each run (`search_run.params`)."]
    dev = store.query("SELECT * FROM deviation ORDER BY id")
    if dev:
        lines += ["", "## Protocol deviations", ""]
        lines += [f"- v{d['protocol_version']} ({d['created_at']}): {d['description']}. Reason: {d['reason']}" for d in dev]
    return "\n".join(lines) + "\n"
