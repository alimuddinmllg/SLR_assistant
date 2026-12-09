"""Accuracy benchmarks on public data: `slr bench metadata` and `slr bench screening`."""

from __future__ import annotations

from typing import Any


def _pct(v: Any) -> str:
    return "–" if v is None else f"{100 * v:.1f} %"


def metadata_markdown(res: dict[str, Any]) -> str:
    lines = ["## PDF metadata (page 1)", "",
             f"{res['n_papers']} PDFs. Accuracy per field (correct / papers whose reference has that field).", ""]
    for mode, label in (("offline", "Page only (`--no-lookup`)"), ("lookup", "With OpenAlex/Crossref check (default)")):
        if mode not in res:
            continue
        lines += [f"**{label}**", "", "| Set | Papers | Title | First author | Year | DOI | Venue |", "|---|---|---|---|---|---|---|"]
        for s, v in res[mode].items():
            f = v["fields"]
            cells = [f"{_pct(f[k]['accuracy'])} ({f[k]['correct']}/{f[k]['n']})" if f[k]["n"] else "–"
                     for k in ("title", "first_author", "year", "doi", "venue")]
            lines.append(f"| {s} | {v['papers']} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def screening_markdown(res: dict[str, Any]) -> str:
    lines = ["## Ranking and screening suggestions (SYNERGY+)", "",
             "| Review | Records | Included | AUC | WSS@95 | Recall @10 % | Recall @20 % | Includes kept by suggestions | "
             "Suggested to exclude |", "|---|---|---|---|---|---|---|---|---|"]
    for p in res["reviews"]:
        if "error" in p:
            lines.append(f"| {p['review']} | failed: {p['error'][:60]} | | | | | | | |")
            continue
        lines.append(f"| {p['review']} | {p['n']} | {p['n_included']} | {p['auc']} | {p['wss_at_95']} | "
                     f"{_pct(p['recall_at_10pct'])} | {_pct(p['recall_at_20pct'])} | {_pct(p['suggestion_recall'])} | "
                     f"{_pct(p['workload_cut'])} |")
    m = res["mean"]
    lines.append(f"| **mean** | | | {m['auc']} | {m['wss_at_95']} | {_pct(m['recall_at_10pct'])} | "
                 f"{_pct(m['recall_at_20pct'])} | {_pct(m['suggestion_recall'])} | {_pct(m['workload_cut'])} |")
    return "\n".join(lines) + "\n"
